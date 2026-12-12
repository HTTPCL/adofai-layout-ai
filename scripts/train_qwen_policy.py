"""LoRA-tune Qwen2.5-1.5B to choose left/right for each tile.

The corpus rows come from `build_policy_dataset.py`: a string of bend magnitudes
in, a string of `l`/`r`/`s` out, one character per tile. Only the answer half is
scored - the prompt is masked - so the model learns the shape grammar and
nothing about the tokenisation of the rhythm.

    python scripts/train_qwen_policy.py --data data/policy --out models/qwen_policy

Everything is sized for a 8 GB laptop GPU: 4-bit is avoided on purpose (it needs
bitsandbytes, which is fragile on Windows), so the model stays in bf16 and the
memory goes to gradient checkpointing instead.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

SYSTEM = (
    "你是 ADOFAI 谱面排版器。输入是一串数字，表示每一块砖的转弯角度，"
    "单位是 45 度：0 直行、1 转 45 度、2 转 90 度、3 转 135 度、4 转 180 度；"
    "字母 p 表示这一块上有暂停。"
    "输出必须和输入等长，每块一个字符：l 向左转、r 向右转、s 直行（输入为 0 时只能用 s）。"
    "好排版的要求：整体推进、少回穿、弯的方向成组而不是逐块抖动。"
)


class PolicyRows(Dataset):
    def __init__(self, path: Path, tokenizer, limit: int = 0, seed: int = 0):
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit and len(self.rows) > limit:
            random.Random(seed).shuffle(self.rows)
            self.rows = self.rows[:limit]
        self.tokenizer = tokenizer
        # The answer is tokenised one character at a time on purpose. Left alone,
        # the BPE merges runs like "ll" into a single token, and then the model
        # would be trained on a vocabulary the constrained decoder never emits.
        self.char_ids = {
            ch: tokenizer.encode(ch, add_special_tokens=False)[0] for ch in "lrs"
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": row["input"]},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = [self.char_ids[ch] for ch in row["output"]]
        eos = [self.tokenizer.eos_token_id]
        input_ids = prompt_ids + answer_ids + eos
        labels = [-100] * len(prompt_ids) + answer_ids + eos
        return {"input_ids": input_ids, "labels": labels}


def collate(batch, pad_id: int):
    length = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), length), -100, dtype=torch.long)
    attention = torch.zeros((len(batch), length), dtype=torch.long)
    for row, item in enumerate(batch):
        size = len(item["input_ids"])
        input_ids[row, :size] = torch.tensor(item["input_ids"])
        labels[row, :size] = torch.tensor(item["labels"])
        attention[row, :size] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}


@torch.no_grad()
def evaluate(model, loader, limit: int = 40) -> dict:
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    batches = 0
    for index, batch in enumerate(loader):
        if index >= limit:
            break
        batch = {k: v.to(model.device) for k, v in batch.items()}
        out = model(**batch)
        loss_sum += float(out.loss)
        batches += 1
        shift_logits = out.logits[:, :-1]
        shift_labels = batch["labels"][:, 1:]
        mask = shift_labels != -100
        predicted = shift_logits.argmax(-1)
        correct += int((predicted[mask] == shift_labels[mask]).sum())
        total += int(mask.sum())
    model.train()
    return {
        "loss": round(loss_sum / max(1, batches), 4),
        "token_accuracy": round(correct / max(1, total), 4),
        "tokens": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", default="data/policy")
    parser.add_argument("--out", default="models/qwen_policy")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--eval-rows", dest="eval_rows", type=int, default=120)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-len", dest="max_len", type=int, default=1280)
    parser.add_argument("--log-every", dest="log_every", type=int, default=20)
    parser.add_argument(
        "--resume",
        default="",
        help="continue from an existing LoRA adapter instead of starting a new one",
    )
    parser.add_argument(
        "--ss-prob",
        dest="ss_prob",
        type=float,
        default=0.0,
        help="scheduled sampling: replace this share of the answer prefix with the "
        "model's own prediction, so it learns to recover from its own mistakes",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        use_kernels=False,
    )
    model.to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.resume:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        lora = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = PolicyRows(Path(args.data) / "train.jsonl", tokenizer, limit=args.rows, seed=args.seed)
    holdout = PolicyRows(Path(args.data) / "eval.jsonl", tokenizer, limit=args.eval_rows, seed=args.seed + 1)
    loader = DataLoader(
        train, batch_size=args.batch, shuffle=True, collate_fn=lambda b: collate(b, tokenizer.pad_token_id)
    )
    eval_loader = DataLoader(
        holdout, batch_size=args.batch, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_token_id)
    )
    print(f"rows train={len(train)} eval={len(holdout)}")

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.0}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    steps_per_epoch = math.ceil(len(loader) / args.accum)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.03
    )

    model.train()
    step = 0
    micro = 0
    running = 0.0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(max(1, math.ceil(args.epochs))):
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            if batch["input_ids"].shape[1] > args.max_len:
                batch["input_ids"] = batch["input_ids"][:, : args.max_len]
                batch["labels"] = batch["labels"][:, : args.max_len]
                batch["attention_mask"] = batch["attention_mask"][:, : args.max_len]
            if args.ss_prob > 0:
                # DAgger without a second dataset: run the model on the clean
                # prefix, then feed its own wrong tokens back in and score the
                # gold answer. One extra forward, no collection pass.
                with torch.no_grad():
                    guess = model(
                        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    ).logits.argmax(-1)
                corrupted = batch["input_ids"].clone()
                targets = corrupted[:, 1:]
                labels = batch["labels"]
                where = labels[:, 1:] != -100
                swap = where & (torch.rand(where.shape, device=where.device) < args.ss_prob)
                targets[swap] = guess[:, :-1][swap]
                batch["input_ids"] = corrupted
            out = model(**batch)
            loss = out.loss / args.accum
            loss.backward()
            running += float(out.loss.detach())
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                metrics = evaluate(model, eval_loader, limit=6)
                print(
                    f"step {step}/{total_steps} loss {running / (args.log_every * args.accum):.4f} "
                    f"eval {metrics} peak {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB "
                    f"elapsed {int(time.time() - started)}s",
                    flush=True,
                )
                running = 0.0
                # The adapter is 17 MB, so checkpointing is nearly free - and a
                # run that gets killed at step 60 of 250 should not lose the 60.
                ckpt = Path(args.out) / "checkpoint"
                ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ckpt)
                (ckpt / "step.txt").write_text(str(step), encoding="utf-8")
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    metrics = evaluate(model, eval_loader, limit=60)
    print("final", metrics)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "train_report.json").write_text(
        json.dumps(
            {
                "base": args.model,
                "rows": len(train),
                "epochs": args.epochs,
                "steps": step,
                "eval": metrics,
                "seconds": int(time.time() - started),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("saved", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

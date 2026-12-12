# Curated chart data

Put the charts you consider good under `data/good/`. Subfolders are fine; the
ingest command scans recursively for `*.adofai`.

Do not rename or edit the files. The pipeline hashes the original bytes and
stores the hash in the manifest, so duplicates and changed files are visible.

If you have local `.zip` packs, run the importer first; it extracts `.adofai`,
removes visual effects and verifies timing:

```powershell
cd <仓库根目录>
.\.venv\Scripts\python.exe -m adofai_layout.cli import-archive `
  --root downloads `
  --out data\good `
  --manifest data\import_manifest.jsonl
```

Only use archives you have the right to use. TUF's robots.txt declares
`ai-train=no`, so this project does not bulk-download from TUF.

```powershell

# 1. Parse and extract features
.\.venv\Scripts\python.exe -m adofai_layout.cli ingest `
  --root data\good `
  --out data\good_manifest.jsonl

# 2. Build synthetic negatives and train a first taste discriminator
.\.venv\Scripts\python.exe -m adofai_layout.cli train `
  --positives-manifest data\good_manifest.jsonl `
  --dataset data\training.jsonl `
  --out models\taste.json `
  --negatives 3

# 3. Score a chart
.\.venv\Scripts\python.exe -m adofai_layout.cli score `
  --chart output\demo\rosette.adofai `
  --model models\taste.json
```

The first model is a linear discriminator over handcrafted features. It is a
baseline, not the final taste model. With 1000+ positives it will tell us whether
the feature set is sufficient before spending time on a sequence or image model.

If you later have charts you consider bad, put them under `data/bad/`; a future
training pass will use them as real negatives instead of only synthetic ones.

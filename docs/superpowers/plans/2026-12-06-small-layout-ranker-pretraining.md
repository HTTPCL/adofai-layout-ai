# Small Layout Ranker Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the experimental ranker on CUDA and prepare same-chart human calibration.

**Architecture:** Generate paired examples before scoring; both sides share a context window and a fixed source split. Train linear and MLP scorers on the same weak labels, and compare them with the installed ensemble.

**Tech Stack:** Existing ADOFAI helpers, NumPy, PyTorch, CUDA.

**Spec:** `docs/superpowers/specs/2026-12-06-small-layout-ranker-design.md`

## Global Constraints

Use 17 global and 16 local inputs, `33 → 32 → 16 → 1`, and verify real flip timing within `1e-6 ms`. Keep the existing default until new-source human validation. Qwen-VL is a separate offline comparison.

## Review Focus

Reject stale data snapshots; keep source siblings together; leave exact local flips unlabeled; reuse the same feature context within each pair; verify saved weights work on CPU.

### Task 1: GPU experiment and calibration set

**Files:** `scripts/train_small_ranker.py`, `tests/test_small_ranker.py`.

- [ ] Implement matched-context feature extraction and source-grouped dataset generation, including weak synthetic and unlabeled real-flip pairs.
- [ ] Implement `--manifest`, `--out`, `--device`, `--seed`, and `--epochs` in the experimental CLI. Persist the split, checkpoint, test report, and pilot A/B page in the run directory.
- [ ] Verify source grouping, feature invariance, timing, checkpoint reload, and the full project test suite.
- [ ] Run on the actual corpus with `--device cuda`, and report held-out results without promoting a model on synthetic metrics.

# BDG Pseudo-Multipress Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a standalone BDG API v2 exporter and a versioned ADOFAI Layout AI input path that turns simultaneous markers into sequential pseudo-press route turns without shifting original hit times.

**Architecture:** Keep BDG integration in an independent plugin folder (`integrations/bdg-adofai-layout-ai`) with a small renderer and Node main-process bridge that invokes the local CLI using argv. Add a focused Python core module/schema that expands marker counts into strictly increasing target times, applies local-BPM route-heading turns, separately computes playback rotation/effective BPM, and validates serialized timing before delivery. Preserve the existing `from-ticks` interface and behavior.

**Tech Stack:** Python 3.10+, existing ADOFAI Layout AI modules and pytest; vanilla JavaScript in the BDG plugin, BDG Plugin API v2, Node child_process and temporary files; no new Python runtime dependencies.

**Spec:** `docs/superpowers/specs/2026-12-11-bdg-pseudo-multipress-export-design.md`

## Global Constraints

- BDG plugin API version is 2; use `registerExporter`, `api.project.snapshot()`, `api.project.bpmAtBeat()` and `api.callMain()`.
- Route-turn formula is `min(30, 15 + 0.125 * max(0, BPM - 60))`; each of N−1 pseudo tiles starts at `base_angle / (N - 1)`, with the next source hit counter-turning the accumulated route change.
- Group beat positions after rounding to 1e-6; tempo at a change boundary comes from BDG `bpmAtBeat(beat)`.
- Preserve every original hit time; do not silently merge/drop markers or delay original hits.
- Route-heading turns do not set duration. Compute playback rotation/effective BPM separately to preserve all source hit times; if angle/tempo constraints cannot represent an interval, fail closed.
- Reparse exported `.adofai` and verify timing; target timing error is at most 0.001 ms.
- Do not shell-concatenate commands, download/install code, copy audio, or modify BDG host/project data.
- Existing `from-ticks` behavior must remain compatible; do not commit or discard unrelated working tree changes.

## Review Focus

- Multiple marker groups separated by less than their desired pseudo duration: test angle shrinkage and exact preservation of the next original hit.
- Tempo boundary inside or exactly at a pseudo cluster: test `bpmAtBeat` boundary BPM and resulting generated speed event.
- Same beat represented as floating point noise across tracks: test 1e-6 normalization without collapsing distinct nearby beats.
- Trailing multi-press with no next marker: test documented chart-tail extension and unchanged original hits.
- Missing/invalid CLI, subprocess timeout, cancellation, or output validation failure: test no final partial file and actionable UI error.

---

### Task 1: Define and validate the structured export request

**Files:**
- Create: `src/adofai_layout/bdg_export.py`
- Test: `tests/test_bdg_export.py`

**Interfaces:**
- Produces `BDG_EXPORT_SCHEMA_VERSION = 1` and `parse_bdg_request(data: object) -> BDGExportRequest`.
- `BDGExportRequest` carries ordered marker groups (`beat`, `time_ms`, `bpm`, `count`), song metadata, and schema version; avoid depending on BDG JavaScript types.

- [ ] **Step 1: Write failing schema tests** for valid v1 input, unsupported version, empty groups, non-finite/negative values, invalid counts/BPM, and descending beat/time order.
- [ ] **Step 2: Run `py -3.12 -m pytest tests/test_bdg_export.py -q`** and confirm the new interface is missing.
- [ ] **Step 3: Implement immutable request/group dataclasses and strict parser** in `bdg_export.py`; reject unknown schema versions and malformed fields with actionable `ValueError`s.
- [ ] **Step 4: Run the focused tests** and confirm all parser cases pass.

### Task 2: Expand grouped markers into BPM-aware pseudo-press route turns

**Files:**
- Modify: `src/adofai_layout/bdg_export.py`
- Test: `tests/test_bdg_export.py`

**Interfaces:**
- Produces `base_pseudo_angle(bpm: float) -> float` and `expand_pseudo_presses(request: BDGExportRequest) -> ExpandedBDGInput`.
- Expanded object records target ticks, original-hit indices, pseudo-tile indices, requested/applied route turns, per-segment source BPM, compensation turns and tail-extension diagnostics.

- [ ] **Step 1: Add failing formula and expansion tests**: 60/100/140/180/<60 BPM; double/triple/N press counts; floating beat noise; multiple tracks already grouped by marker count; route-turn compensation; interval preservation; terminal group extension.
- [ ] **Step 2: Run those tests** and verify expected failures.
- [ ] **Step 3: Implement route-turn formula and deterministic hit-time subdivision**. For each source interval ending in a group with N markers, divide the unchanged interval among the original arrival and N−1 inserted intervals; attach N−1 route-turn deltas of `base/(N−1)` and an opposite accumulated delta to the original arrival. A terminal group extends the track using the documented source-BPM interval and reports added duration.
- [ ] **Step 4: Test dense intervals**; keep source times unchanged and preserve formula-derived route turns while recomputing playback rotation/effective BPM; fail if legal game limits cannot represent the interval. Never reinterpret route turn as tile duration.
- [ ] **Step 5: Run focused tests** and confirm all formula/grouping/spacing tests pass.

### Task 3: Generate, serialize, and independently verify route turns and timing

**Files:**
- Modify: `src/adofai_layout/bdg_export.py`
- Modify: `src/adofai_layout/cli.py`
- Test: `tests/test_bdg_export.py`

**Interfaces:**
- Produces `build_bdg_chart(request: BDGExportRequest, out_file: Path, *, seed: int = 7) -> dict[str, object]`.
- Adds a CLI command `bdg-export --request PATH --out PATH [--seed N]` that writes one `.adofai` plus a JSON report and returns nonzero on any failed validation.

- [ ] **Step 1: Add failing end-to-end tests** for ordinary hits, pseudo-hit counts, tempo changes, route-turn compensation, dense interval handling, terminal group, serialized reload timing, invalid file and legacy `from-ticks` compatibility.
- [ ] **Step 2: Run focused tests** and confirm failures.
- [ ] **Step 3: Implement chart construction with separate geometry and timing quantities**. Set each tile's route heading from the expanded signed turn deltas. Determine each segment's playback rotation from the reference-chart motif and use SetSpeed/effective BPM to reproduce exact target interval time. The geometry turn for pseudo presses and the time rotation must never share one field. Retain source-hit indices to validate original markers independently.
- [ ] **Step 4: Serialize to a temporary file, reparse, and validate** expected tile count, event validity, monotonic simulated times, all original-hit timestamps within 0.001 ms, and each route heading delta against the requested/compensating turn. Atomically publish only after success. Include schema/formula version, source/applied route turns, source/generated BPM mapping, tail extension and timing drift in report.
- [ ] **Step 5: Wire CLI parser and handler** without changing `from-ticks`; ensure errors go to stderr and exit nonzero.
- [ ] **Step 6: Run focused tests and existing CLI tests**; confirm structured export works and old command remains unchanged.

### Task 4: Implement the standalone BDG API v2 exporter

**Files:**
- Create: `integrations/bdg-adofai-layout-ai/manifest.json`
- Create: `integrations/bdg-adofai-layout-ai/renderer.js`
- Create: `integrations/bdg-adofai-layout-ai/main.js`
- Create: `integrations/bdg-adofai-layout-ai/README.md`
- Create: `integrations/bdg-adofai-layout-ai/test/renderer.test.js` (or the repo's supported JS test location)

**Interfaces:**
- Renderer registers one `api.ui.registerExporter` action and calls main handler `export-chart` with v1 request, executable path, and selected output path.
- Main handler returns `{ok: true, report}` or `{ok: false, error}`; it never writes into the BDG project.

- [ ] **Step 1: Add tests with mocked API/snapshot** for regular marker collection, hidden tracks, `bpm`/`twirl`/`multi` exclusion, 1e-6 beat grouping, tempo boundary via `bpmAtBeat`, save cancellation and user-facing errors.
- [ ] **Step 2: Run JS tests** and verify the missing plugin implementation fails as expected.
- [ ] **Step 3: Implement renderer** with localized exporter label, visible normal-marker scan, beat normalization, local BPM and song metadata capture, save dialog, and `api.callMain`; exclude hidden and control tracks by suffix-aware type matching.
- [ ] **Step 4: Implement main process bridge** with configurable local CLI path (default `adofai-layout`), argv-only spawning, timeout, isolated temp directory, request JSON, output/report checks, no-overwrite behavior, and `finally` cleanup. Do not invoke shell or download anything.
- [ ] **Step 5: Add manifest and plugin README** documenting BDG API v2 install location, local CLI setup, pseudo-press semantics, tempo mapping, no-audio-copy policy, and limitations.
- [ ] **Step 6: Run plugin tests and static syntax checks**; confirm cancellation and failures leave no final or temporary artifacts.

### Task 5: Documentation, integration checks, and release notes

**Files:**
- Modify: `README.md`
- Modify: `docs/WORKFLOWS.zh-CN.md`
- Modify: `docs/PLUGIN_DESIGN.zh-CN.md`
- Test: existing Python suite and BDG plugin tests

- [ ] **Step 1: Add docs tests/checks** for local links and documented CLI help/arguments.
- [ ] **Step 2: Document** standalone integration install, CLI command example, limitations, pseudo-angle formula and human/game validation requirement; clarify BDG integration is not a general third-party Python plugin API.
- [ ] **Step 3: Run `py -3.12 -m pytest -q`** and the plugin JS test/syntax commands; record exact results.
- [ ] **Step 4: Run a small local structured export fixture**, reload it with the project's loader checker, verify report timing values, and inspect generated action floors.
- [ ] **Step 5: Summarize remaining manual gates**: install under the actual BDG host, export a multi-track tempo-change project, verify audio alignment and brick visuals in game. Do not claim game acceptance from automated tests.

## Self-Review

- **Spec coverage:** request schema and failure validation (Task 1); formula/grouping/turn compensation/spacing/tail (Task 2); geometry-vs-time generation, reload, timing, atomic output and old CLI compatibility (Task 3); API v2 exporter, temp lifecycle, cancellation and secure local process invocation (Task 4); discoverability and final automated/manual validation (Task 5).
- **Step scan:** each implementation step has concrete outputs and tests; no tasks depend on uncommitted changes being absent.
- **Type consistency:** Task 1 defines request/group values; Task 2 consumes and returns expansion; Task 3 consumes request and publishes CLI; Task 4 serializes the documented v1 JSON and invokes the CLI.
- **Review Focus tests:** tight interval (Task 2/3), tempo boundary (Task 2/4), float grouping (Task 2/4), trailing group (Task 2/3), process/cancel failures (Task 4).
- **Proportion:** five separable deliverables, Python core/CLI and external BDG plugin are independently testable before end-to-end integration.

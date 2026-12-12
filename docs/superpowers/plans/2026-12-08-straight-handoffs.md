# Straight Handoffs Implementation Plan

**Goal:** Keep short, mixed-rhythm connectors from turning the straight stroke that follows them off the axes; improve whole-chart search without reintroducing arcs.

**Architecture:** Use a short heading lookahead before pruning sign choices, then keep a diverse set of real route states for the next window. Try legal alternative whole-section tempi when they create more opportunities for square strokes, and check all selected charts after export/reload.

**Constraints:** Same input hits, sections and window bounds in each comparison; no per-hit retiming, added pauses or new curve templates. Preserve the classic and prior experiment outputs.

- [x] Add a regression for the First Town opening with a window split inside its connector; run it against the previous orthogonal search.
- [x] Implement and compare bounded heading lookahead and route handoff diversity at fixed beam widths. Keep the previous search available as a control.
- [x] Propose a bounded set of mixed-section tempi from the existing legal constant-tempo candidates. Check the unchanged candidate and alternatives against actual exported geometry.
- [x] Re-run First Town, Side Story and the three holdouts; compare the exported charts. Keep the new search opt-in while the alignment, local advance and Twirl tradeoffs remain unresolved.

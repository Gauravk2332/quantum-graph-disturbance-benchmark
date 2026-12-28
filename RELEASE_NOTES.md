# v1.2.1 (28 December 2026)

Final review release. Changes to the demo, documentation and tests only. Both locked experiments, their protocols, raw scores, metrics and model choices are unchanged, and both were rerun in full with byte-identical results.

- Demo: explains the forest motivation, marks example data and research results separately, outlines the cleared cells, highlights the edge between them, and links to the code, walkthrough and audit.
- Demo fixes: Pair 8 looked broken in the rewired view because its random rewiring returns the original graph, which the page now says. Rewired edges no longer appear to pass through other cells. The histogram axis showed 12.5% as "13%". Cell text contrast, screen-reader descriptions, mobile navigation and a small overflow on very narrow screens were corrected.
- Windows: `.gitattributes` keeps files byte-identical on checkout, because line-ending conversion would break the SHA-256 manifests. `docs/extract_demo.py` now reads and writes UTF-8 explicitly.
- Tests: `test_demo.py` checks the published page against the saved results and recomputes its distributions with separate circuit code.
- README: results table and demo link at the top, complete reproduction steps, and a note that the edge-sums baseline was added during the audit.

# Final package — v1.2 (28 December 2026)

This is a documentation and evidence-integrity update to the independently reviewed v1.1 package. No new model tuning, scientific performance claim or modification to either locked experimental protocol was made.

- Preserved the frozen original benchmark, supplementary code and protocols, and all recorded numerical outputs.
- Added an accessible walkthrough and corrected the distinction between adjacency alignment, chronological continuity and topology generalization.
- Highlighted the fairer fresh classical baselines and exact-vs-finite-shot model-selection caveat.
- Clarified mean pooling without editing the frozen code.
- Prior independent full reruns reproduced the raw primary score tables, selection records and supplementary summary byte for byte. A separate release validation verifies the saved score tables and matching invariants.
- Scientific scope: synthetic eight-node graphs, CPU simulation, no hardware or quantum advantage. No claim of reproducing forest ecology or a published research result exactly.
- AI assistance and independent AI review are documented. Portfolio-owner personal verification remains pending.

The original archive is retained privately. This copy contains the reproducible benchmark and does not contain CVs, private communications, or personal records.

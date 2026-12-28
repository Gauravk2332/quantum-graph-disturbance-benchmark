# Independent audit of version 1.0

26 December 2026, independent AI review. Verdict: **GO WITH FIXES**. The locked v1 result is correct and reproduces exactly. One secondary baseline was unfairly weak, and two limits were missing from the README. Both are fixed here without touching the v1 code or outputs. The portfolio owner's personal verification is separate and still pending.

## Integrity and reproduction

- Archive SHA-256 `d48514366af74ea659b35526addbcbd6369f585b849d01499201cb66e326b3fd` matches. All 17 manifest entries and all 3 pre-run hashes match.
- With the pinned package versions, 16 of 16 tests pass.
- A full rerun gives byte-identical `metrics.csv`, `primary_pair_scores.csv` and `selected_models.json`. The two PNG files differ as bytes; `make_figures.py` draws them from the same data.
- Every reported primary number was recomputed from the raw pair scores with separate code and agrees.
- The pre-run hashes sit in the same archive as the results, so they show consistency. They cannot prove to a third party that the protocol was fixed first.

## Component checks

| Item | Result |
|---|---|
| Pair generator | Correct on 40,000 new pairs: uniform dates and strata, label equals adjacency, same count, date, degrees and final observation. |
| Rewiring | Exactly exchangeable. The full law of the rewired graph with the lost cells marked is the same in both classes, by enumerating all 576 rewirings. The v1 test checked only the edge probability. 0.7% of rewirings return the true graph, which is harmless. |
| Leakage | None found. On 10,000 fresh pairs, rewired, no-edge and history models score 49.4% to 50.9%. |
| Circuit | Matches a separate gate-by-gate simulator to 4e-16 for all four settings. |
| Kernel | Equals the mean Bhattacharyya coefficient, unit diagonal, positive semidefinite to rounding. |
| GNN backpropagation | Matches finite differences to about 2e-10 away from ReLU switching points. The v1 test checked only that the loss fell. The class docstring says "sum pool"; the code uses the mean, consistently in both passes. |
| Bayes score | Matches a brute-force sum over every hypothesis with full Gaussian densities. |
| Tuning | Validation only; the test set is generated after all fits. **Not equal across methods:** 16 settings for each quantum map, 4 for heat, 2 for the GNN. |
| Pair ranking and bootstrap | Correct. The interval covers test pairs only. Resampling the five training seeds too gives +43.7 to +50.0 points instead of +45.4 to +48.4. |

## Supplementary run on a fresh, locked test seed

The heat baseline needed a result-affecting correction, so its protocol was hashed and a new test seed locked before scoring. The v1 training and validation seeds were reused. 1,000 pairs, noise 0.2, mean of five fits.

| Method | Pair ranking | Balanced accuracy |
|---|---:|---:|
| Quantum map, true edges | 95.78% | 87.82% |
| Quantum map, rewired edges | 49.44% | 50.46% |
| Quantum map, no edges | 50.62% | 50.10% |
| Trained GNN | 99.98% | 98.22% |
| Edge sums of loss and squared loss, linear SVM | 99.76% | 96.85% |
| Heat diffusion, tuned with 16 settings | 93.16% | 77.03% |
| Heat diffusion as in v1 | 71.98% | 64.05% |
| Join count | 91.80% | 84.35% |
| Quantum map, 65,536 shots per date | 88.44% | 80.06% |
| Quantum map, 8,192 shots per date | 86.60% | 78.24% |
| Quantum map, 1,024 shots per date | 79.20% | 71.65% |

| Contrast in pair ranking | Difference | 95%, pairs | 95%, pairs and seeds |
|---|---:|---:|---:|
| True minus rewired edges | +46.34 | +44.76 to +47.88 | +43.78 to +48.74 |
| Quantum minus tuned heat | +2.62 | +1.26 to +4.02 | +0.16 to +4.98 |
| Quantum minus edge sums | -3.98 | -4.98 to -3.04 | -6.18 to -2.28 |
| GNN minus quantum | +4.20 | +3.30 to +5.16 | +2.52 to +6.38 |

A first launch with seed 463200 was stopped after 9 min 20 s because some heat fits did not converge. It wrote and showed no score. An iteration cap was added and a new seed, 463201, was locked. Some capped heat fits may still be short of their best score. Shots were drawn for training, validation and test alike.

The edge-sums baseline was designed during the audit, after looking at audit data (seeds 990xxx), not at either test set. It is evidence that a simple classical method is enough. It is not a result planned in v1.

## Why 96.10% and 99.90%

1. **The ZZ term writes adjacency into the counts.** Pair members have the same losses, date and degrees, so only the position of the losses relative to the edges differs. With rewired edges that relation is random and the score returns to 50%.
2. **The signal is small and hidden in low-variance directions.** The two members of a pair differ by about 0.026 in a unit-length feature vector. The mean and variance of the count give about 51%, and statistics up to fourth order about 76%. The SVM needs a very large C to amplify the rest. Raising C from 100 to 100,000 moves single-scene accuracy from about 60-65% to 89%. The same smallness is why finite shots hurt. Circuit angles matter as well: gentle angles such as (0.35, 0.25, 0.35) give 88%, larger ones 69% to 78% (exploratory circuit settings). The design review tried only larger angles, which explains its lower 75-76%. That was a weakness of the review's quick check, not a v1 error.
3. **The fixed map loses node detail.** Eight noisy values become nine count probabilities per date before anything is learned. Ten times more training pairs raise ranking only from about 97% to 98%.
4. **The GNN cleans the noise first.** It sees each node and its neighbours before pooling and can learn a threshold. Doing this by hand has the same effect: clipping small losses before the join count lifted it from about 92% to nearly 99% on audit data.
5. **Ranking is easier than classifying.** Pair ranking compares two scenes that share their date and final snapshot. Classifying one scene needs a single threshold for all scenes, so 96.10% ranking goes with 88.58% balanced accuracy.

## Why this is not quantum advantage or ecological validation

- A trained GNN and a linear model on a few edge sums both beat the quantum map on the same inputs.
- Eight qubits are simulated exactly in milliseconds. No hardware, scaling or runtime comparison was made, and performance falls at realistic shot counts.
- The task was designed so that adjacency is the only signal. A good score shows that the circuit can read adjacency here, and nothing wider.
- The data are synthetic: a 2x4 grid, one event, Gaussian noise and a label defined by us. No imagery, forest age, maturity or field data are involved.

## Allowed claim

"In a synthetic eight-node test, a fixed quantum feature map recovered adjacency information that the same circuit with rewired edges did not (about 96% against 49% pair ranking, exact simulation). A small GNN and a simple classical edge statistic did better."

## Exploratory diagnostics

Exploratory implementation-audit checks are summarized above; the public release retains the frozen benchmark, supplementary code, tests and raw results.

## Version 1.2 clarification (28 December 2026)

The fixed grid and matched loss history isolate spatial adjacency, not chronological continuity. Both classes have six continuously covered cells and the same terminal observation. Degree-preserving permutations preserve graph spectra and isomorphism: this is an attribute–adjacency alignment test, not a generalization across different topologies. The finite-shot SVM grid caps C at 1,000 while exact uses up to 100,000; this comparison measures the end-to-end tuned pipelines, not a pure shot-noise causal effect. The GNN uses mean pooling; its frozen source docstring is historical and imprecise. Code, locked protocols, original raw scores, supplementary raw scores and numerical summaries were preserved.

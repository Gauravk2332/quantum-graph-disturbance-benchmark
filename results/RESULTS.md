# Frozen first held-out benchmark (historical result)

Date: 26 December 2026. Results from benchmark.py with the frozen protocol in protocol.json, not Claude's earlier design pilot. Code and protocol SHA256 hashes were recorded before this run in pre_run_manifest.sha256. Sixteen unit tests passed (tests.txt). Total runtime for training and evaluation was approximately 50 CPU seconds of wall time on this computer; timings are environment-specific.

## Primary result (sigma 0.2)

Numbers below are averages across five separately trained models on the **same** 1,000 fresh held-out matched pairs (2,000 observations). Fixed-rule results are repeated in metrics.csv for convenient alignment, not independent runs.

| Method | Pair ranking | Balanced accuracy |
|---|---:|---:|
| Quantum feature map, true adjacency | 96.10% | 88.58% |
| Quantum feature map, degree-preserving rewired adjacency | 49.24% | 49.46% |
| Quantum feature map, no edges | 50.48% | 49.72% |
| Classical trained message-passing GNN | 99.90% | 98.43% |
| Classical join count | 91.25% | 84.20% |
| Classical heat diffusion + history | 70.80% | 63.87% |
| Classical sorted historical features (no graph) | 48.54% | 49.47% |
| Final snapshot only | 50.00% | 50.00% |
| Known-generator Bayes marginal score | 100.00% | 99.90% |

Primary contrast: true adjacency minus rewired adjacency = +46.86 percentage points (pair bootstrap 95% percentile interval +45.36 to +48.38 pp, conditional on the five fits). The correct adjacency quantum map captures meaningful spatial information in this designed task. The same class of circuit on rearranged edges (with same degrees) and the edge-free map are near chance. The trained GNN is stronger; this experiment does not support a quantum advantage. The classical join-count statistic is also strong.

The finite-noise ranking is not accuracy on a real forest map. The task is classifying synthetic clearing geometry, not old-growth detection. Positive and negative share chronology; neither is uninterrupted continuous forest. This is a deliberately restricted test of historical spatial structure, not identification of age or ecological maturity. Both samples' newest observations are identical by construction.

Robustness: with models frozen after fitting at sigma=.2, quantum true-edge pair ranking is 100%, 99.94%, 96.10%, 84.58%, 73.86% at sigma 0, .1, .2, .3, .4. The GNN gets 100%, 100%, 99.90%, 95.04%, 84.18%. Rewired edge ranking remains near 50% throughout. See metrics.csv and noise_curve.png for the full table. These are correlated stress tests on the same latent scenes; they are not separate experimental replications.

## Original independent review checklist (completed subsequently)

Check both generator matching and conditional rewiring exchangeability; audit no label leakage, exact final duplicate equality, sampling prior and Bayes scoring; check ZZ feature map and independent dense comparison; verify GNN forward/backprop and training, tuning by validation only, metrics/tie tolerance/bootstrapping. Reproduce the full locked run and compare saved scores rather than tuning for a better result. Check why this run gives different values from Claude's exploratory checks (different feature/tuning configurations, data and seeds; ranking vs balanced accuracy). Report no advantage, no novelty, no hardware, and explicitly identify the personal verification still owed. Fix genuine issues separately with a new version and if any result-affecting change is needed, preserve this run and use a newly locked independent test seed.

**Read the supplementary audit before comparing classical baselines.** This historical table contains an under-tuned heat baseline; the fresh audit reports 93.16% after improved tuning and a different held-out seed. The fresh comparison is preferred.

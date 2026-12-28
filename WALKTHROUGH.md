# A short walkthrough

## The question

Can a small quantum-derived feature map distinguish spatial arrangements in noisy historical graph observations? This is one deliberately narrow component of the Q-FOREST research direction, not a system for detecting ancient forests.

Imagine eight cells, arranged as two rows of four:

    A — B — C — D
    |   |   |   |
    E — F — G — H

In one example, cells A and B had zero cover at a historical observation; in another, A and C did. (The actual generator matches degree strata, so this picture is just intuition.) The final observation is identical within each matched pair. Both examples therefore require historical information, and the distinguishing label is whether the two affected cells are adjacent.

![Example matched scenes](results/pair_example.png)

The generator uses four observations, one disturbed historical date, two affected cells and Gaussian measurement noise. It holds the graph, disturbance date, two affected nodes' degree stratum and terminal observation fixed within a pair. The labels do not represent forest age, maturity or real ecology.

## How the circuit turns a graph into numbers

1. Use one qubit per cell, start in a uniform superposition.
2. Encode observed cover with local Z phases and connect neighbors with ZZ phases. Those ZZ terms depend on the supplied adjacency.
3. Apply X rotations to turn the phases into observable differences in computational-basis measurement probabilities.
4. Count how many measured bits are 1. This gives nine probability bins for each date. Concatenate square roots of the four distributions, normalized by 2, to form a 36-dimensional feature vector.
5. Train a classical linear SVM using the features. Its inner product is the average Bhattacharyya coefficient of the distributions.

The circuit is fixed; the model is hybrid because the quantum-derived representation is passed to a classical classifier. All numerical evidence comes from CPU simulation.

## How we know the adjacency matters

Run the same feature map with true edges, degree-preserving permuted edges, and no edges. The permutation leaves the underlying grid structure unchanged, but scrambles its alignment with historical disturbance. The near-chance controls show the true map was using adjacency information rather than just counting affected cells. The final-only baseline ties each pair by construction.

## What the fresh independent audit found

![Fresh held-out benchmark](audit/results_supplement/comparison.png)

| Method | Pair ranking | Balanced accuracy |
|---|---:|---:|
| Classical trained GNN | 99.98% | 98.22% |
| Classical edge sums + SVM | 99.76% | 96.85% |
| Exact quantum map, true edges | 95.78% | 87.82% |
| Tuned classical heat diffusion | 93.16% | 77.03% |
| Quantum map, rewired edges | 49.44% | 50.46% |
| Quantum map, no edges | 50.62% | 50.10% |

Pair ranking asks which of the two matched scenes gets the higher score. Balanced accuracy asks whether individual scenes can be classified correctly; these are different tasks. The edge-sums baseline was designed during the audit, on separate audit data. Results average five separate fits evaluated on the same 1,000 previously held-out pairs. The true-minus-rewired ranking gap is 46.34 percentage points, with a paired-and-training-seed bootstrap interval of 43.78–48.74 points.

Finite-shot sampling weakens the measured end-to-end pipeline: 79.20% ranking with 1,024 shots per date and 88.44% at 65,536. The exact and sampled SVM regularization grids differ, so this is not a controlled estimate of shot noise alone.

## Why it matters and what it does not prove

The benchmark confirms graph sensitivity in a small quantum-inspired representation. Strong simple classical controls actually outperform the quantum map, so no quantum advantage is claimed. It does not test real forest imagery, different graph topologies, chronological continuity, hardware performance or ecological maturity. A future experiment could isolate chronological persistence with equal loss totals and test real attributed graphs. Those experiments have not been performed.

## Re-run it

See [README](README.md) for installation and commands. Run the tests first; the frozen original writes to its results directory, and the supplementary run refuses to overwrite its existing results directory. Run in a separate copy to preserve the saved evidence. The [audit](audit/AUDIT.md) explains the independent checks, model selection, and limitations.

# HQCNN-MNIST run report: quick

Generated 2026-11-19T17:02:17Z from `configs/quick.yaml`.

> **Reduced run.** This run uses a reduced protocol (train_limit=3000, val_limit=600, test_limit=2000, noisy_limit=20, analysis limit=10, 1 seed, 2 epochs). Its numbers check that the pipeline works; they are not results.

> **Synthetic noise model.** Noise comes from the calibration snapshot `synthetic-a`, which uses illustrative values, not a real device. Noisy-simulator numbers describe that model only.

## Acceptance criteria

| Criterion | Target | Value | Status |
|---|---|---|---|
| Noiseless test accuracy, hybrid vs classical control B0 (mean over seeds) | within 0.5 pp | -2.80 pp | not met |
| Noisy simulator degradation vs noiseless (M0, noisy-evaluation images) | <= 2.0 pp | 15.00 pp | not met |
| Hardware subset with M1 agrees with noisy simulator | within 95% CI | no hardware run in this version | not evaluated |
| Same-seed re-run reproduces noiseless test accuracy | within 0.1 pp | 0.00 pp | met |

## Stage A: noiseless simulation

| Model | Test accuracy (mean ± std) | Seeds |
|---|---|---|
| hybrid | 52.00% ± 0.00 | 1 |
| B0 | 54.80% ± 0.00 | 1 |
| B1 | 34.40% ± 0.00 | 1 |
| B2 | 68.60% ± 0.00 | 1 |

McNemar's test, hybrid vs B0 on the test set:

| Seed | b (hybrid right, B0 wrong) | c (hybrid wrong, B0 right) | p-value |
|---|---|---|---|
| 0 | 283 | 339 | 0.0274 |

Ablations (hybrid model, one setting changed):

| Ablation | Value | Seed | Test accuracy |
|---|---|---|---|
| n_layers | 1 | 0 | 21.90% |
| entangler | ring | 0 | 40.20% |

Reproducibility: same-seed re-run gave 52.00% and 52.00% (0.00 pp apart).

## Noisy simulation

Layout [0, 1, 2, 3, 4, 5, 6, 7] (SWAPs needed: 0), ESP 0.6395, 1024 shots per circuit, 20 images from the hardware evaluation subset.

| Mode | Accuracy | 95% CI | Macro-F1 | NLL | ECE |
|---|---|---|---|---|---|
| noiseless | 60.00% | 38.66% to 78.12% | 0.5244 | 1.8233 | 0.4101 |
| M0 | 45.00% | 25.82% to 65.79% | 0.3567 | 1.9387 | 0.2802 |
| M1 | 45.00% | 25.82% to 65.79% | 0.3533 | 1.9223 | 0.2771 |
| M2 | 60.00% | 38.66% to 78.12% | 0.5244 | 1.8343 | 0.4125 |

M0 is the raw noisy result, M1 adds readout-error mitigation, and M2 adds zero-noise extrapolation (gate folding with scale factors 1, 3, 5) on top of M1. The noiseless row uses exact expectation values.

## Stage B: noise-aware fine-tuning

Fine-tuned on the noisy simulator with finite-shot parameter-shift gradients: 4 images per epoch, 1 epoch, 4.7 min.

|  | Accuracy |
|---|---|
| M0 before Stage B | 45.00% |
| M0 after Stage B | 45.00% |
| M1 after Stage B | 45.00% |

## Section 9: error analysis

Expectation-value residuals (noisy M0 minus ideal) per qubit:

| Qubit | Mean residual | Variance |
|---|---|---|
| 0 | +0.0180 | 0.0057 |
| 1 | -0.0116 | 0.0056 |
| 2 | -0.0197 | 0.0265 |
| 3 | -0.1894 | 0.0114 |
| 4 | +0.0128 | 0.0486 |
| 5 | -0.1270 | 0.0196 |
| 6 | -0.0217 | 0.0388 |
| 7 | +0.0139 | 0.0504 |

Noise-channel ablation (exact expectations, one channel switched on at a time):

| Noise | Accuracy | Change vs ideal |
|---|---|---|
| ideal | 70.00% | +0.00 pp |
| all | 60.00% | -10.00 pp |
| readout | 70.00% | +0.00 pp |
| depol_1q | 70.00% | +0.00 pp |
| depol_2q | 60.00% | -10.00 pp |
| thermal | 70.00% | +0.00 pp |

Per-gate sensitivity (extra depolarising noise on the CNOT at one chain position):

| Position | p | Accuracy | Change vs all-channel noise |
|---|---|---|---|
| 0 | 0.02 | 60.00% | +0.00 pp |
| 1 | 0.02 | 60.00% | +0.00 pp |
| 2 | 0.02 | 60.00% | +0.00 pp |
| 3 | 0.02 | 60.00% | +0.00 pp |
| 4 | 0.02 | 60.00% | +0.00 pp |
| 5 | 0.02 | 60.00% | +0.00 pp |
| 6 | 0.02 | 60.00% | +0.00 pp |

Per-qubit importance (accuracy change when that qubit's ⟨Z⟩ is set to 0):

| Qubit | Ideal | Noisy |
|---|---|---|
| 0 | -30.00 pp | -10.00 pp |
| 1 | -10.00 pp | -20.00 pp |
| 2 | -20.00 pp | -20.00 pp |
| 3 | -10.00 pp | +0.00 pp |
| 4 | -10.00 pp | +0.00 pp |
| 5 | -20.00 pp | -10.00 pp |
| 6 | -20.00 pp | -10.00 pp |
| 7 | -40.00 pp | -30.00 pp |

Layout comparison:

| Layout | ESP | Cost | Accuracy |
|---|---|---|---|
| [0, 1, 2, 3, 4, 5, 6, 7] | 0.6395 | 0.2752 | 60.00% |
| [1, 2, 3, 4, 5, 6, 7, 8] | 0.6469 | 0.2779 | 60.00% |

Regression of accuracy on ESP: not computed (needs at least 2 layouts whose ESP and accuracy both vary).

Drift: `synthetic-a` 45.00% vs `synthetic-b` 45.00%, difference +0.00 pp (95% CI +0.00 to +0.00 pp).

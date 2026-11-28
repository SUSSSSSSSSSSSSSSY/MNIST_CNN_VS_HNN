# HQCNN-MNIST run report: full

Generated 2026-11-23T05:23:28Z from `configs/full.yaml`.

> **Reduced run.** This run uses a reduced protocol (noisy_limit=500, analysis limit=200). Its numbers check that the pipeline works; they are not results.

> **Synthetic noise model.** Noise comes from the calibration snapshot `synthetic-a`, which uses illustrative values, not a real device. Noisy-simulator numbers describe that model only.

## Acceptance criteria

| Criterion | Target | Value | Status |
|---|---|---|---|
| Noiseless test accuracy, hybrid vs classical control B0 (mean over seeds) | within 0.5 pp | -0.61 pp | not met |
| Noisy simulator degradation vs noiseless (M0, noisy-evaluation images) | <= 2.0 pp | 0.00 pp | met |
| Hardware subset with M1 agrees with noisy simulator | within 95% CI | no hardware run in this version | not evaluated |
| Same-seed re-run reproduces noiseless test accuracy | within 0.1 pp | 0.00 pp | met |

## Stage A: noiseless simulation

| Model | Test accuracy (mean ± std) | Seeds |
|---|---|---|
| hybrid | 98.03% ± 0.20 | 3 |
| B0 | 98.63% ± 0.10 | 3 |
| B1 | 97.99% ± 0.44 | 3 |
| B2 | 98.66% ± 0.19 | 3 |

McNemar's test, hybrid vs B0 on the test set:

| Seed | b (hybrid right, B0 wrong) | c (hybrid wrong, B0 right) | p-value |
|---|---|---|---|
| 0 | 50 | 137 | 0.0000 |
| 1 | 40 | 107 | 0.0000 |
| 2 | 67 | 95 | 0.0336 |

Ablations (hybrid model, one setting changed):

| Ablation | Value | Seed | Test accuracy |
|---|---|---|---|
| n_layers | 1 | 0 | 97.03% |
| n_layers | 2 | 0 | 98.13% |
| n_layers | 3 | 0 | 97.85% |
| n_layers | 5 | 0 | 98.09% |
| n_qubits | 4 | 0 | 97.09% |
| n_qubits | 6 | 0 | 97.84% |
| n_qubits | 8 | 0 | 97.85% |
| n_qubits | 10 | 0 | 98.03% |
| entangler | chain | 0 | 97.85% |
| entangler | ring | 0 | 97.87% |
| entangler | all | 0 | 97.94% |
| reupload | False | 0 | 97.85% |
| reupload | True | 0 | 97.64% |

Reproducibility: same-seed re-run gave 97.85% and 97.85% (0.00 pp apart).

## Noisy simulation

Layout [0, 1, 2, 3, 4, 5, 6, 7] (SWAPs needed: 0), ESP 0.6395, 1024 shots per circuit, 500 images from the hardware evaluation subset.

| Mode | Accuracy | 95% CI | Macro-F1 | NLL | ECE |
|---|---|---|---|---|---|
| noiseless | 98.00% | 96.36% to 98.91% | 0.9800 | 0.1104 | 0.0265 |
| M0 | 98.00% | 96.36% to 98.91% | 0.9800 | 0.1969 | 0.1186 |
| M1 | 98.00% | 96.36% to 98.91% | 0.9800 | 0.1761 | 0.1019 |
| M2 | 98.00% | 96.36% to 98.91% | 0.9800 | 0.1169 | 0.0354 |

M0 is the raw noisy result, M1 adds readout-error mitigation, and M2 adds zero-noise extrapolation (gate folding with scale factors 1, 3, 5) on top of M1. The noiseless row uses exact expectation values.

## Stage B: noise-aware fine-tuning

Fine-tuned on the noisy simulator with finite-shot parameter-shift gradients: 100 images per epoch, 1 epoch, 128.8 min.

|  | Accuracy |
|---|---|
| M0 before Stage B | 98.00% |
| M0 after Stage B | 97.60% |
| M1 after Stage B | 97.60% |

## Section 9: error analysis

Expectation-value residuals (noisy M0 minus ideal) per qubit:

| Qubit | Mean residual | Variance |
|---|---|---|
| 0 | +0.0437 | 0.0065 |
| 1 | +0.0523 | 0.0209 |
| 2 | -0.0046 | 0.0615 |
| 3 | -0.0393 | 0.0761 |
| 4 | +0.0440 | 0.1045 |
| 5 | +0.0335 | 0.1029 |
| 6 | +0.0504 | 0.0958 |
| 7 | +0.0497 | 0.1057 |

Noise-channel ablation (exact expectations, one channel switched on at a time):

| Noise | Accuracy | Change vs ideal |
|---|---|---|
| ideal | 98.50% | +0.00 pp |
| all | 98.50% | +0.00 pp |
| readout | 98.50% | +0.00 pp |
| depol_1q | 98.50% | +0.00 pp |
| depol_2q | 98.50% | +0.00 pp |
| thermal | 98.50% | +0.00 pp |

Per-gate sensitivity (extra depolarising noise on the CNOT at one chain position):

| Position | p | Accuracy | Change vs all-channel noise |
|---|---|---|---|
| 0 | 0.005 | 98.50% | +0.00 pp |
| 0 | 0.01 | 98.50% | +0.00 pp |
| 0 | 0.02 | 98.50% | +0.00 pp |
| 1 | 0.005 | 98.50% | +0.00 pp |
| 1 | 0.01 | 98.50% | +0.00 pp |
| 1 | 0.02 | 98.50% | +0.00 pp |
| 2 | 0.005 | 98.50% | +0.00 pp |
| 2 | 0.01 | 98.50% | +0.00 pp |
| 2 | 0.02 | 98.50% | +0.00 pp |
| 3 | 0.005 | 98.50% | +0.00 pp |
| 3 | 0.01 | 98.50% | +0.00 pp |
| 3 | 0.02 | 98.50% | +0.00 pp |
| 4 | 0.005 | 98.50% | +0.00 pp |
| 4 | 0.01 | 98.50% | +0.00 pp |
| 4 | 0.02 | 98.50% | +0.00 pp |
| 5 | 0.005 | 98.50% | +0.00 pp |
| 5 | 0.01 | 98.50% | +0.00 pp |
| 5 | 0.02 | 98.50% | +0.00 pp |
| 6 | 0.005 | 98.50% | +0.00 pp |
| 6 | 0.01 | 98.50% | +0.00 pp |
| 6 | 0.02 | 98.50% | +0.00 pp |

Per-qubit importance (accuracy change when that qubit's ⟨Z⟩ is set to 0):

| Qubit | Ideal | Noisy |
|---|---|---|
| 0 | +0.00 pp | +0.00 pp |
| 1 | -0.50 pp | +0.00 pp |
| 2 | +0.00 pp | +0.50 pp |
| 3 | +0.00 pp | +0.50 pp |
| 4 | +0.00 pp | +0.00 pp |
| 5 | +0.00 pp | +0.00 pp |
| 6 | -9.50 pp | -9.00 pp |
| 7 | -16.50 pp | -12.00 pp |

Layout comparison:

| Layout | ESP | Cost | Accuracy |
|---|---|---|---|
| [0, 1, 2, 3, 4, 5, 6, 7] | 0.6395 | 0.2752 | 98.50% |
| [1, 2, 3, 4, 5, 6, 7, 8] | 0.6469 | 0.2779 | 98.50% |
| [2, 3, 4, 5, 6, 7, 8, 9] | 0.6415 | 0.2840 | 98.50% |
| [3, 4, 5, 6, 7, 8, 9, 10] | 0.6591 | 0.3098 | 98.50% |
| [4, 5, 6, 7, 8, 9, 10, 11] | 0.6499 | 0.3188 | 98.50% |

Regression of accuracy on ESP: not computed (needs at least 2 layouts whose ESP and accuracy both vary).

Drift: `synthetic-a` 98.00% vs `synthetic-b` 98.00%, difference +0.00 pp (95% CI +0.00 to +0.00 pp).

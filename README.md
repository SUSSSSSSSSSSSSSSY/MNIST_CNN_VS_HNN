# Classical and hybrid quantum-classical networks for MNIST

Two handwritten-digit classifiers and the experiments comparing them:

- **`mnist_nn.py`**: a small fully connected network (784 → 128 → 10) written in plain NumPy, with
  hand-written backpropagation and SGD with momentum.
- **`hqcnn/`**: HQCNN-MNIST v0.1, a hybrid network. A CNN encoder compresses each image to
  8 numbers, an 8-qubit parameterised quantum circuit (PennyLane) processes them, and a linear head
  outputs the 10 class scores. The package trains it, compares it with classical baselines, evaluates
  it on a noisy quantum simulator with error mitigation, and runs an error analysis.
- **`small_mlp.py`**: a fully classical 784 → 33 → 10 network with about the same number of parameters
  as the hybrid (26,245 vs 26,794), trained the same way, for a size-matched comparison.

Everything runs on a classical computer: the quantum circuit is simulated. The noise model uses a
**synthetic** calibration (`configs/calibration/`), not data from a real quantum device.

## Setup

Python 3.12:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-hqcnn.txt   # Windows
# .venv/bin/python -m pip install -r requirements-hqcnn.txt         # macOS / Linux
```

MNIST (about 12 MB) is downloaded into `data/` on first use.

## Running

```bash
# Classical NumPy network
python mnist_nn.py --epochs 10 --hidden 128

# Hybrid: one training run
python -m hqcnn train --config configs/quick.yaml --variant hybrid --seed 0 --out runs/try

# Hybrid: the whole protocol (training, baselines, ablations, noisy evaluation, Stage B, error analysis)
python -m hqcnn pipeline --config configs/quick.yaml --out runs/quick      # smoke test, minutes
python -m hqcnn pipeline --config configs/full.yaml --out runs/full        # many hours

# Size-matched classical comparison (needs a finished full run for the hybrid numbers)
python small_mlp.py --hidden 33 --hybrid-runs runs/full_10h/stage_a

# Tests
python -m pytest tests -q
```

Any config value can be overridden on the command line, for example
`--set eval.noisy_limit=500 --set analysis.limit=200`. The pipeline writes `report.md` and
`summary.json` into its output folder.

## Layout

| Path | Contents |
|---|---|
| `hqcnn/config.py` | Default settings, YAML loading and validation |
| `hqcnn/data.py` | MNIST download, stratified splits, standardisation |
| `hqcnn/circuits.py` | The quantum circuit: angle encoding, Rot + CNOT layers, measurement |
| `hqcnn/models.py` | CNN encoder, quantum layer, the hybrid network and baselines B0-B2 |
| `hqcnn/train.py` | Training loop (Adam, cosine decay, early stopping) |
| `hqcnn/noise.py` | Calibration files, qubit layouts, noise model, readout mitigation |
| `hqcnn/evaluate.py` | Noisy evaluation, including zero-noise extrapolation |
| `hqcnn/metrics.py` | Accuracy, F1, NLL, calibration error, confidence intervals, McNemar's test |
| `hqcnn/pipeline.py`, `report.py` | The full protocol and its report |
| `configs/` | `full.yaml` (full protocol), `quick.yaml` (smoke test), synthetic calibrations |
| `tests/` | Unit and integration tests, including an independent NumPy circuit simulator |
| `runs/` | Results: `full_10h/` (full training data, 3 seeds), `small_mlp/`, `quick/` |

## Results

From `runs/full_10h/report.md` and `runs/small_mlp/comparison.json`. Test accuracy on the 10,000-image
MNIST test set, mean ± standard deviation over 3 seeds:

| Model | Parameters | Test accuracy |
|---|---|---|
| Hybrid (CNN encoder + 8-qubit circuit) | 26,794 | 98.03% ± 0.20 |
| B0: circuit replaced by a classical 8 → 8 layer | 26,794 | 98.63% ± 0.10 |
| B1: random circuit, not trained | 26,794 | 97.99% ± 0.44 |
| B2: no middle block | 26,722 | 98.66% ± 0.19 |
| MLP 784 → 33 → 10 (no convolutions) | 26,245 | 96.81% ± 0.34 |
| NumPy MLP 784 → 128 → 10 (`mnist_nn.py`, one seed) | 101,770 | 97.81% |

- The hybrid beats a classical network of the same size, but only because of its convolutional
  encoder: replacing or removing the quantum circuit (B0, B2) gives higher accuracy.
- On the noisy simulator (500 images, 1024 shots), accuracy is unchanged at 98.0%. Noise does make
  the model's confidence less reliable, and zero-noise extrapolation removes most of that effect.
- The run used 500 images for the noisy evaluation and 200 for the error analysis, so those parts
  are reduced versions of the full protocol.

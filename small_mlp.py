"""A fully classical MLP 784 -> 33 -> 10 (26,245 parameters), trained exactly like the hybrid and
compared with it.

Training reuses hqcnn.train.train_run with configs/full.yaml: the same train/val split and
standardisation, Adam at lr 1e-3 with cosine decay, gradient clipping, early stopping, 10 epochs and
seeds 0, 1, 2. Only the architecture differs. The comparison reads the hybrid, B0 and B2 runs from
runs/full_10h/stage_a and writes runs/small_mlp/comparison.json.

    .venv\\Scripts\\python.exe small_mlp.py [--hidden 33] [--hybrid-runs runs/full_10h/stage_a]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hqcnn import metrics as M
from hqcnn.config import PROJECT_ROOT, load_config
from hqcnn.data import build_datasets
from hqcnn.train import train_run, write_json


class SmallMLP(nn.Module):
    """784 -> hidden (ReLU) -> 10, the same shape as mnist_nn.py but smaller."""

    is_quantum = False

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))

    def forward(self, x):
        return self.net(x)

    def classical_parameters(self):
        return list(self.parameters())

    def quantum_parameters(self):
        return []


def load_run(run_dir: Path) -> tuple:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return metrics, np.load(run_dir / "predictions.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hidden", type=int, default=33)
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--hybrid-runs", default="runs/full_10h/stage_a")
    parser.add_argument("--out", default="runs/small_mlp")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    seeds = cfg["protocol"]["seeds"]
    out, ref = PROJECT_ROOT / args.out, PROJECT_ROOT / args.hybrid_runs
    datasets = build_datasets(cfg)
    y_test = datasets["test"].tensors[1].numpy()
    name = f"MLP-{args.hidden}"

    for seed in seeds:
        r = train_run(cfg, name, seed, out / f"seed{seed}", datasets=datasets,
                      model_fn=lambda c, v: SmallMLP(args.hidden))
        print(f"{name} seed {seed}: test {r['test_accuracy']:.4f} ({r['epochs_run']} epochs)")

    models = {name: out / "seed{}", "hybrid": ref / "hybrid_seed{}", "B0": ref / "B0_seed{}",
              "B2": ref / "B2_seed{}"}
    table, preds = {}, {}
    for model, pattern in models.items():
        runs = [load_run(Path(str(pattern).format(s))) for s in seeds]
        preds[model] = [p for _, p in runs]
        for key in ("test_accuracy", "nll", "ece", "macro_f1"):
            vals = np.array([m[key] for m, _ in runs])
            table.setdefault(model, {})[key] = {"mean": vals.mean(), "std": vals.std(ddof=1), "values": vals}
        table[model]["n_params"] = runs[0][0]["n_params"]["total"]
        table[model]["best_epochs"] = [m["best_epoch"] + 1 for m, _ in runs]

    mcnemar = [{"seed": s, **M.mcnemar(y_test, preds["hybrid"][i], preds[name][i])}
               for i, s in enumerate(seeds)]
    write_json({"table": table, "mcnemar_hybrid_vs_mlp": mcnemar}, out / "comparison.json")

    print(f"\n{'model':8} {'params':>7}  {'test accuracy':>16}  {'NLL':>6}  {'ECE':>6}  best epochs")
    for model, t in table.items():
        a = t["test_accuracy"]
        print(f"{model:8} {t['n_params']:7,}  {a['mean'] * 100:6.2f}% +/- {a['std'] * 100:.2f}  "
              f"{t['nll']['mean']:6.4f}  {t['ece']['mean']:6.4f}  {t['best_epochs']}")
    print("\nMcNemar, hybrid vs MLP (b = hybrid right & MLP wrong, c = the reverse):")
    for m in mcnemar:
        print(f"  seed {m['seed']}: b {m['b']:4d}  c {m['c']:4d}  p {m['p_value']:.4g}")


if __name__ == "__main__":
    main()

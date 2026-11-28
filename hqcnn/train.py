"""Stage A training (Section 5): Adam with separate classical/quantum learning rates, cosine decay,
gradient clipping and early stopping on validation loss."""
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import metrics as M
from .circuits import circuit_metrics, to_qasm
from .config import dump_config
from .data import build_datasets
from .models import build_model, count_parameters


def to_jsonable(obj):
    """Convert numpy/torch values to plain Python; NaN and inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, allow_nan=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, lr_classical: float, lr_quantum: float, epochs: int, final_factor: float):
    """Adam with param groups [classical, quantum] and a per-epoch cosine decay to final_factor."""
    groups = [{"params": model.classical_parameters(), "lr": lr_classical}]
    quantum = model.quantum_parameters()
    if quantum:
        groups.append({"params": quantum, "lr": lr_quantum})
    optimizer = torch.optim.Adam(groups)

    def factor(epoch):
        e = min(epoch, epochs)
        return final_factor + (1 - final_factor) * (1 + math.cos(math.pi * e / epochs)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class EarlyStopping:
    """Stop after `patience` epochs without a strictly lower validation loss."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best = math.inf
        self.best_epoch = -1
        self.counter = 0
        self._calls = 0

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best:
            self.best, self.best_epoch, self.counter = val_loss, self._calls, 0
        else:
            self.counter += 1
        self._calls += 1
        return self.counter >= self.patience


@torch.no_grad()
def predict_logits(model, dataset, batch_size: int = 512) -> tuple:
    """(logits, labels) for a whole TensorDataset, in eval mode."""
    model.eval()
    x, y = dataset.tensors
    logits = torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])
    return logits, y


def classification_metrics(logits, y) -> dict:
    probs = torch.softmax(logits.double(), dim=1).numpy()
    y = np.asarray(y)
    pred = probs.argmax(axis=1)
    return {
        "accuracy": M.accuracy(y, pred),
        "macro_f1": M.macro_f1(y, pred),
        "per_class_accuracy": M.per_class_accuracy(y, pred),
        "confusion": M.confusion_matrix(y, pred).tolist(),
        "nll": M.nll(probs, y),
        "ece": M.ece(probs, y),
        "predictions": pred,
    }


def train_run(cfg: dict, variant: str, seed: int, out_dir, datasets=None, model_fn=None) -> dict:
    """Train one model on the noiseless simulator and write its run directory.

    model_fn(cfg, variant) builds the model after seeding (default build_model); it lets scripts
    train other architectures with the same data, optimiser, schedule and early stopping."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = cfg["train"]
    if t["num_threads"]:
        torch.set_num_threads(t["num_threads"])
    seed_everything(seed)
    datasets = datasets if datasets is not None else build_datasets(cfg)
    model = (model_fn or build_model)(cfg, variant)
    optimizer, scheduler = make_optimizer(model, t["lr_classical"], t["lr_quantum"], t["epochs"],
                                          t["lr_final_factor"])
    quantum = model.quantum_parameters()
    loader = DataLoader(datasets["train"], batch_size=t["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    stopper = EarlyStopping(t["patience"])
    history, best_state, best_val_acc = [], copy.deepcopy(model.state_dict()), 0.0
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(t["epochs"]):
        start = time.perf_counter()
        lrs = [g["lr"] for g in optimizer.param_groups]
        model.train()
        total_loss, correct, seen, grad_norms = 0.0, 0, 0, []
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            if quantum and quantum[0].grad is not None:
                grad_norms.append(float(quantum[0].grad.norm()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            optimizer.step()
            total_loss += float(loss.detach()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            seen += len(yb)
        val_logits, val_y = predict_logits(model, datasets["val"])
        val_loss = float(loss_fn(val_logits, val_y))
        val_acc = float((val_logits.argmax(1) == val_y).float().mean())
        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss / seen,
            "train_accuracy": correct / seen,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr_classical": lrs[0],
            "lr_quantum": lrs[1] if len(lrs) > 1 else None,
            "quantum_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
            "seconds": time.perf_counter() - start,
        })
        stop = stopper.step(val_loss)
        if stopper.best_epoch == epoch:
            best_state, best_val_acc = copy.deepcopy(model.state_dict()), val_acc
        scheduler.step()
        if stop:
            break

    model.load_state_dict(best_state)
    logits, y = predict_logits(model, datasets["test"])
    cm = classification_metrics(logits, y)
    preds = cm.pop("predictions")
    metrics = {
        "variant": variant,
        "seed": seed,
        "test_accuracy": cm.pop("accuracy"),
        "val_accuracy": best_val_acc,
        **cm,
        "n_params": count_parameters(model),
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
    }
    dump_config(cfg, out / "config.yaml")
    write_json(history, out / "history.json")
    write_json(metrics, out / "metrics.json")
    np.save(out / "predictions.npy", preds.astype(np.int64))
    qweights = model.middle.weights.detach().clone() if model.is_quantum else None
    torch.save({"state_dict": model.state_dict(), "quantum_weights": qweights, "variant": variant,
                "config": cfg}, out / "checkpoint.pt")
    if model.is_quantum:
        m = cfg["model"]
        with torch.no_grad():
            phi = model.angles(datasets["test"].tensors[0][:1])[0]
        args = (m["n_qubits"], m["n_layers"], m["entangler"], m["reupload"])
        (out / "circuit.qasm").write_text(to_qasm(phi.numpy(), qweights.numpy(), *args), encoding="utf-8")
        write_json(circuit_metrics(*args), out / "circuit_metrics.json")
    return {"variant": variant, "seed": seed, "run_dir": str(out), "test_accuracy": metrics["test_accuracy"],
            "val_accuracy": best_val_acc, "epochs_run": len(history)}


def load_run_model(cfg: dict, run_dir):
    """Rebuild a trained model from a run directory's checkpoint."""
    ck = torch.load(Path(run_dir) / "checkpoint.pt")
    model = build_model(cfg, ck["variant"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model

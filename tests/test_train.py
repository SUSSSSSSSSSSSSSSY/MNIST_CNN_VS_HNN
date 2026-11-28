import json
import math

import numpy as np
import pytest
import torch

from conftest import TINY


def _cfg(**over):
    from hqcnn.config import load_config

    return load_config(TINY, overrides=over)


@pytest.mark.parametrize("variant,n_groups", [("hybrid", 2), ("B0", 1), ("B1", 1), ("B2", 1)])
def test_optimizer_groups_and_cosine_schedule(variant, n_groups):
    from hqcnn.models import build_model
    from hqcnn.train import make_optimizer

    model = build_model(_cfg(), variant)
    opt, sched = make_optimizer(model, lr_classical=1e-3, lr_quantum=1e-2, epochs=4, final_factor=0.1)
    assert isinstance(opt, torch.optim.Adam)
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs == ([1e-3, 1e-2] if n_groups == 2 else [1e-3])
    for _ in range(2):
        opt.step()
        sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([x * 0.55 for x in lrs])
    for _ in range(2):
        opt.step()
        sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([x * 0.1 for x in lrs])


def test_early_stopping():
    from hqcnn.train import EarlyStopping

    es = EarlyStopping(3)
    assert [es.step(v) for v in [1.0, 0.9, 0.95, 0.96, 0.97]] == [False, False, False, False, True]
    assert es.best == 0.9 and es.best_epoch == 1


def test_train_run_artifacts_and_learning(tmp_path):
    from hqcnn.train import train_run

    # 4096 images x 3 epochs: measured 0.41 / 0.53 test accuracy (seeds 0 / 1), chance is 0.1
    cfg = _cfg(**{"train.epochs": 3, "data.train_limit": 4096})
    res = train_run(cfg, "hybrid", 0, tmp_path / "run")
    d = tmp_path / "run"
    assert res["variant"] == "hybrid" and res["seed"] == 0 and res["epochs_run"] == 3
    assert res["test_accuracy"] > 0.2
    for f in ("config.yaml", "history.json", "metrics.json", "checkpoint.pt", "predictions.npy",
              "circuit.qasm", "circuit_metrics.json"):
        assert (d / f).exists(), f
    hist = json.loads((d / "history.json").read_text())
    assert len(hist) == 3
    for key in ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr_classical",
                "lr_quantum", "quantum_grad_norm"):
        assert key in hist[0], key
    assert hist[0]["quantum_grad_norm"] > 0 and hist[0]["lr_quantum"] == pytest.approx(0.01)
    met = json.loads((d / "metrics.json").read_text())
    assert met["test_accuracy"] == pytest.approx(res["test_accuracy"])
    assert len(met["per_class_accuracy"]) == 10 and np.array(met["confusion"]).shape == (10, 10)
    assert np.array(met["confusion"]).sum() == 128
    for key in ("macro_f1", "nll", "ece", "n_params", "best_epoch", "epochs_run"):
        assert key in met, key
    ck = torch.load(d / "checkpoint.pt")
    assert set(ck) >= {"state_dict", "quantum_weights", "variant", "config"}
    assert tuple(ck["quantum_weights"].shape) == (1, 4, 3)
    preds = np.load(d / "predictions.npy")
    assert preds.shape == (128,)


def test_classical_variant_has_no_circuit_files(tmp_path):
    from hqcnn.train import train_run

    train_run(_cfg(), "B2", 0, tmp_path / "b2")
    assert not (tmp_path / "b2" / "circuit.qasm").exists()
    hist = json.loads((tmp_path / "b2" / "history.json").read_text())
    assert hist[0]["lr_quantum"] is None and hist[0]["quantum_grad_norm"] is None
    ck = torch.load(tmp_path / "b2" / "checkpoint.pt")
    assert ck["quantum_weights"] is None


def test_same_seed_reproduces(tmp_path):
    from hqcnn.train import train_run

    a = train_run(_cfg(), "hybrid", 0, tmp_path / "a")
    b = train_run(_cfg(), "hybrid", 0, tmp_path / "b")
    assert a["test_accuracy"] == b["test_accuracy"]
    assert np.array_equal(np.load(tmp_path / "a" / "predictions.npy"), np.load(tmp_path / "b" / "predictions.npy"))

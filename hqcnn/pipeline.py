"""The full HQCNN-MNIST v0.1 protocol: Stage A, noisy simulation, Stage B, Section 9, summary, report."""
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from . import metrics as M
from .circuits import to_qasm
from .config import dump_config, resolve_path
from .data import build_datasets
from .evaluate import expectations, sample_counts
from .models import build_model
from .noise import (candidate_layouts, choose_layout, esp, expvals_from_counts, layout_cost,
                    load_calibration, mitigate_readout, noisy_device, readout_errors, swaps_needed)
from .report import write_report
from .train import classification_metrics, load_run_model, seed_everything, train_run, write_json

SINGLE_CHANNELS = ("readout", "depol_1q", "depol_2q", "thermal")


def _log(msg: str) -> None:
    print(f"[hqcnn {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rel(path: Path, root: Path) -> str:
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def _value_tag(value) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


# ----------------------------------------------------------------------------- helpers

class QuantumContext:
    """The trained hybrid model's pieces needed to evaluate its circuit on any simulator."""

    def __init__(self, model, cfg):
        m = cfg["model"]
        self.model = model
        self.n = m["n_qubits"]
        self.kw = dict(n_qubits=m["n_qubits"], n_layers=m["n_layers"], entangler=m["entangler"],
                       reupload=m["reupload"])
        self.weights = model.middle.weights.detach().double().numpy()

    @torch.no_grad()
    def angles(self, x) -> np.ndarray:
        self.model.eval()
        return self.model.angles(x).double().numpy()

    @torch.no_grad()
    def logits(self, z) -> torch.Tensor:
        return self.model.head(torch.as_tensor(np.asarray(z), dtype=torch.float32))

    def accuracy(self, z, y) -> float:
        return M.accuracy(y, self.logits(z).argmax(1).numpy())

    def ideal(self, phi) -> np.ndarray:
        return expectations(phi, self.weights, device=qml.device("default.qubit", wires=self.n), mode="M0",
                            **self.kw)

    def analytic(self, phi, calib, layout, channels, extra_cnot=None) -> np.ndarray:
        dev = noisy_device(calib, layout, channels, extra_cnot=extra_cnot)
        return expectations(phi, self.weights, device=dev, mode="M0", **self.kw)

    def counts_z(self, phi, calib, layout, channels, shots, seed):
        dev = noisy_device(calib, layout, channels, seed=seed)
        counts = sample_counts(phi, self.weights, device=dev, shots=shots, **self.kw)
        return counts, np.stack([expvals_from_counts(c, self.n) for c in counts])


def _mode_summary(ctx, z, y) -> dict:
    cm = classification_metrics(ctx.logits(z), y)
    pred = cm.pop("predictions")
    k = int(np.sum(pred == y))
    acc = cm.pop("accuracy")
    return {"accuracy": acc, "ci95": list(M.wilson_interval(k, len(y))), **cm, "_pred": pred}


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _readout_or_zero(calib, layout, channels) -> np.ndarray:
    """Readout errors used for M1; zero when readout noise is not simulated."""
    if "readout" in channels:
        return readout_errors(calib, layout)
    return np.zeros((len(layout), 2))


# ----------------------------------------------------------------------------- steps

def _stage_a(cfg, out, datasets) -> dict:
    p = cfg["protocol"]
    root = out / "stage_a"
    runs = []
    for seed in p["seeds"]:
        for variant in p["variants"]:
            _log(f"Stage A: {variant} seed {seed}")
            r = train_run(cfg, variant, seed, root / f"{variant}_seed{seed}", datasets=datasets)
            r["run_dir"] = _rel(r["run_dir"], out)
            runs.append(r)
    table = {}
    for variant in p["variants"]:
        accs = [r["test_accuracy"] for r in runs if r["variant"] == variant]
        table[variant] = {"mean": float(np.mean(accs)),
                          "std": float(np.std(accs, ddof=1)) if len(accs) >= 2 else 0.0, "n": len(accs)}
    y_test = datasets["test"].tensors[1].numpy()
    mcn = []
    if "hybrid" in p["variants"] and "B0" in p["variants"]:
        for seed in p["seeds"]:
            ph = np.load(root / f"hybrid_seed{seed}" / "predictions.npy")
            pb = np.load(root / f"B0_seed{seed}" / "predictions.npy")
            mcn.append({"seed": seed, **M.mcnemar(y_test, ph, pb)})
    ablations = []
    for field, values in p["ablations"].items():
        for value in values:
            for seed in p["ablation_seeds"]:
                _log(f"Stage A ablation: {field}={value} seed {seed}")
                acfg = _with(cfg, "model", field, value)
                d = root / f"ablation_{field}_{_value_tag(value)}_seed{seed}"
                r = train_run(acfg, "hybrid", seed, d, datasets=datasets)
                ablations.append({"field": field, "value": value, "seed": seed,
                                  "test_accuracy": r["test_accuracy"], "run_dir": _rel(d, out)})
    repro = None
    if p["reproducibility_check"]:
        seed = p["seeds"][0]
        _log(f"Stage A: reproducibility re-run of hybrid seed {seed}")
        r = train_run(cfg, "hybrid", seed, root / f"repro_hybrid_seed{seed}", datasets=datasets)
        first = next(x["test_accuracy"] for x in runs if x["variant"] == "hybrid" and x["seed"] == seed)
        repro = {"first": first, "second": r["test_accuracy"], "diff_pp": abs(first - r["test_accuracy"]) * 100}
    return {"runs": runs, "table": table, "mcnemar": mcn, "ablations": ablations, "reproducibility": repro}


def _with(cfg, section, key, value):
    import copy

    new = copy.deepcopy(cfg)
    new[section][key] = value
    return new


def _noisy(cfg, out, ctx, calib, layout, x, y) -> tuple:
    e = cfg["eval"]
    channels = cfg["noise"]["channels"]
    nd = out / "noisy"
    nd.mkdir(parents=True, exist_ok=True)
    m = cfg["model"]
    phi = ctx.angles(x)
    ro = _readout_or_zero(calib, layout, channels)
    _log(f"Noisy simulation: {len(y)} images, layout {list(layout)}")
    z_ideal = ctx.ideal(phi)
    modes = {"noiseless": _mode_summary(ctx, z_ideal, y)}
    raw_counts, z0 = None, None
    if "M0" in e["mitigation"] or "M1" in e["mitigation"]:
        raw_counts, z0 = ctx.counts_z(phi, calib, layout, channels, e["shots"], cfg["noise"]["sim_seed"])
        if "M0" in e["mitigation"]:
            modes["M0"] = _mode_summary(ctx, z0, y)
        if "M1" in e["mitigation"]:
            modes["M1"] = _mode_summary(ctx, mitigate_readout(z0, ro), y)
    if "M2" in e["mitigation"]:
        _log("Noisy simulation: zero-noise extrapolation (M2)")
        dev = noisy_device(calib, layout, channels, seed=cfg["noise"]["sim_seed"])
        z2 = expectations(phi, ctx.weights, device=dev, mode="M2", readout_errors=ro, shots=e["shots"],
                          scale_factors=e["zne_scale_factors"], **ctx.kw)
        modes["M2"] = _mode_summary(ctx, z2, y)
    summary = {
        "layout": list(layout),
        "swaps_needed": swaps_needed(calib, layout, m["entangler"]),
        "esp": esp(calib, layout, m["n_layers"], m["entangler"], m["reupload"]),
        "cost": layout_cost(calib, layout),
        "n_images": int(len(y)),
        "shots": e["shots"],
        "calibration": calib.get("name"),
        **{k: _strip(v) for k, v in modes.items()},
    }
    write_json(summary, nd / "metrics.json")
    write_json(raw_counts or [], nd / "raw_counts.json")
    shutil.copyfile(resolve_path(cfg["noise"]["calibration"]), nd / "calibration.yaml")
    write_json({"layout": list(layout), "swaps_needed": summary["swaps_needed"], "esp": summary["esp"],
                "cost": summary["cost"]}, nd / "layout.json")
    (nd / "circuit.qasm").write_text(to_qasm(phi[0], ctx.weights, **_qasm_kw(cfg)), encoding="utf-8")
    state = {"z_ideal": z_ideal, "z0": z0, "phi": phi,
             "correct_m0": (modes["M0"]["_pred"] == y) if "M0" in modes else None}
    return summary, state


def _qasm_kw(cfg):
    m = cfg["model"]
    return dict(n_qubits=m["n_qubits"], n_layers=m["n_layers"], entangler=m["entangler"], reupload=m["reupload"])


def _stage_b(cfg, out, base_model, datasets, calib, layout, x, y, m0_before) -> dict:
    s = cfg["stage_b"]
    channels = cfg["noise"]["channels"]
    bd = out / "stage_b"
    bd.mkdir(parents=True, exist_ok=True)
    seed = cfg["protocol"]["seeds"][0]
    seed_everything(seed)
    model = build_model(cfg, "hybrid")
    model.load_state_dict(base_model.state_dict())
    model.middle.set_backend(noisy_device(calib, layout, channels, seed=cfg["noise"]["sim_seed"]),
                             "parameter-shift", shots=s["shots"])
    optimizer = torch.optim.Adam([{"params": model.classical_parameters(), "lr": s["lr_classical"]},
                                  {"params": model.quantum_parameters(), "lr": s["lr_quantum"]}])
    loss_fn = torch.nn.CrossEntropyLoss()
    xtr, ytr = datasets["train"].tensors
    history = []
    t0 = time.perf_counter()
    for epoch in range(s["epochs"]):
        start = time.perf_counter()
        gen = torch.Generator().manual_seed(seed + epoch)
        idx = torch.randperm(len(ytr), generator=gen)[: s["images_per_epoch"]]
        model.train()
        total, correct = 0.0, 0
        for i in range(0, len(idx), s["batch_size"]):
            b = idx[i:i + s["batch_size"]]
            _log(f"Stage B: epoch {epoch + 1}, images {i + 1}-{i + len(b)} of {len(idx)} (parameter-shift)")
            optimizer.zero_grad()
            logits = model(xtr[b])
            loss = loss_fn(logits, ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            optimizer.step()
            total += float(loss.detach()) * len(b)
            correct += int((logits.argmax(1) == ytr[b]).sum())
        history.append({"epoch": epoch + 1, "train_loss": total / len(idx), "train_accuracy": correct / len(idx),
                        "n_images": int(len(idx)), "seconds": time.perf_counter() - start})
    model.eval()
    ctx = QuantumContext(model, cfg)
    phi = ctx.angles(x)
    _, z0 = ctx.counts_z(phi, calib, layout, channels, cfg["eval"]["shots"], cfg["noise"]["sim_seed"])
    z1 = mitigate_readout(z0, _readout_or_zero(calib, layout, channels))
    summary = {"n_images_per_epoch": s["images_per_epoch"], "epochs": s["epochs"], "M0_before": m0_before,
               "M0_after": ctx.accuracy(z0, y), "M1_after": ctx.accuracy(z1, y),
               "seconds": time.perf_counter() - t0}
    torch.save({"state_dict": model.state_dict(), "quantum_weights": model.middle.weights.detach().clone(),
                "variant": "hybrid", "config": cfg}, bd / "checkpoint.pt")
    write_json(history, bd / "history.json")
    write_json(summary, bd / "metrics.json")
    return summary


def _regression(xs, ys) -> dict:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(xs) < 2 or np.ptp(xs) == 0 or np.ptp(ys) == 0:
        return {"slope": None, "intercept": None, "r": None}
    slope, intercept = np.polyfit(xs, ys, 1)
    return {"slope": float(slope), "intercept": float(intercept), "r": float(np.corrcoef(xs, ys)[0, 1])}


def _analysis(cfg, out, ctx, calib, layout, datasets, noisy_state) -> dict:
    a = cfg["analysis"]
    channels = cfg["noise"]["channels"]
    xh, yh = datasets["test_hw"].tensors
    lim = a["limit"] if a["limit"] is not None else len(yh)
    x, y = xh[:lim], yh[:lim].numpy()
    phi = ctx.angles(x)
    _log(f"Section 9: {len(y)} images")

    # 1. expectation-value residuals (shot-based M0 vs ideal, noisy-evaluation images)
    result = {}
    if noisy_state["z0"] is not None:
        delta = noisy_state["z0"] - noisy_state["z_ideal"]
        corr = np.nan_to_num(np.corrcoef(delta, rowvar=False), nan=0.0) if len(delta) > 1 else np.eye(ctx.n)
        result["residuals"] = {"mean": delta.mean(0), "var": delta.var(0), "corr": np.atleast_2d(corr)}
    else:
        result["residuals"] = None

    # 2. noise-channel ablation (analytic)
    _log("Section 9: channel ablation")
    z_ideal = ctx.ideal(phi)
    z_all = ctx.analytic(phi, calib, layout, channels)
    ablation = {"ideal": ctx.accuracy(z_ideal, y), "all": ctx.accuracy(z_all, y)}
    for ch in SINGLE_CHANNELS:
        ablation[ch] = ctx.accuracy(ctx.analytic(phi, calib, layout, [ch]), y)
    result["channel_ablation"] = ablation

    # 3. per-gate sensitivity: extra depolarising noise on one chain position
    per_gate = []
    for k in range(ctx.n - 1):
        for p in a["per_gate_p"]:
            _log(f"Section 9: per-gate sensitivity, position {k}, p = {p}")
            acc = ctx.accuracy(ctx.analytic(phi, calib, layout, channels, extra_cnot={k: p}), y)
            per_gate.append({"position": k, "p": p, "accuracy": acc, "delta": acc - ablation["all"]})
    result["per_gate"] = per_gate

    # 4. per-qubit importance: zero one feature at a time
    def importance(z):
        base = ctx.accuracy(z, y)
        out_ = []
        for i in range(ctx.n):
            zz = z.copy()
            zz[:, i] = 0.0
            out_.append(ctx.accuracy(zz, y) - base)
        return out_

    result["per_qubit"] = {"ideal": importance(z_ideal), "noisy": importance(z_all)}

    # 5. layout comparison
    m = cfg["model"]
    lays = candidate_layouts(calib, ctx.n)
    if a["max_layouts"] is not None:
        lays = lays[: a["max_layouts"]]
    rows = []
    for lay in lays:
        _log(f"Section 9: layout {list(lay)}")
        rows.append({"layout": list(lay), "esp": esp(calib, lay, m["n_layers"], m["entangler"], m["reupload"]),
                     "cost": layout_cost(calib, lay),
                     "accuracy": ctx.accuracy(ctx.analytic(phi, calib, lay, channels), y)})
    result["layouts"] = {"rows": rows, "regression": _regression([r["esp"] for r in rows],
                                                                 [r["accuracy"] for r in rows])}

    # 6. drift between two calibration snapshots (shot-based M0, noisy-evaluation images)
    if noisy_state["correct_m0"] is not None:
        _log("Section 9: calibration drift")
        calib_b = load_calibration(a["drift_calibration"])
        _, zb = ctx.counts_z(noisy_state["phi"], calib_b, layout, channels, cfg["eval"]["shots"],
                             cfg["noise"]["sim_seed"])
        y_noisy = noisy_state["y"]
        correct_b = ctx.logits(zb).argmax(1).numpy() == y_noisy
        correct_a = noisy_state["correct_m0"]
        diff, lo, hi = M.paired_diff_ci(correct_a, correct_b)
        result["drift"] = {"calibration_a": calib.get("name"), "calibration_b": calib_b.get("name"),
                           "accuracy_a": float(correct_a.mean()), "accuracy_b": float(correct_b.mean()),
                           "diff_pp": diff * 100, "ci95_pp": [lo * 100, hi * 100]}
    else:
        result["drift"] = None
    ad = out / "analysis"
    ad.mkdir(parents=True, exist_ok=True)
    write_json(result, ad / "section9.json")
    return result


def _acceptance(cfg, stage_a, noisy) -> list:
    acc = cfg["acceptance"]
    rows = []
    t = stage_a["table"]
    if "hybrid" in t and "B0" in t:
        d = (t["hybrid"]["mean"] - t["B0"]["mean"]) * 100
        status, value = ("met" if abs(d) <= acc["noiseless_vs_b0_pp"] else "not met"), f"{d:+.2f} pp"
    else:
        status, value = "not evaluated", "B0 not run"
    rows.append({"id": "noiseless_vs_b0",
                 "criterion": "Noiseless test accuracy, hybrid vs classical control B0 (mean over seeds)",
                 "target": f"within {acc['noiseless_vs_b0_pp']} pp", "value": value, "status": status})
    if noisy is not None and "M0" in noisy:
        deg = (noisy["noiseless"]["accuracy"] - noisy["M0"]["accuracy"]) * 100
        status, value = ("met" if deg <= acc["noisy_degradation_pp"] else "not met"), f"{deg:.2f} pp"
    else:
        status, value = "not evaluated", "M0 not evaluated"
    rows.append({"id": "noisy_degradation",
                 "criterion": "Noisy simulator degradation vs noiseless (M0, noisy-evaluation images)",
                 "target": f"<= {acc['noisy_degradation_pp']} pp", "value": value, "status": status})
    rows.append({"id": "hardware_agreement", "criterion": "Hardware subset with M1 agrees with noisy simulator",
                 "target": "within 95% CI", "value": "no hardware run in this version", "status": "not evaluated"})
    rep = stage_a["reproducibility"]
    if rep is not None:
        status = "met" if rep["diff_pp"] <= acc["reproducibility_pp"] else "not met"
        value = f"{rep['diff_pp']:.2f} pp"
    else:
        status, value = "not evaluated", "check disabled"
    rows.append({"id": "reproducibility", "criterion": "Same-seed re-run reproduces noiseless test accuracy",
                 "target": f"within {acc['reproducibility_pp']} pp", "value": value, "status": status})
    return rows


# ----------------------------------------------------------------------------- driver

def run_pipeline(cfg: dict, out_dir, config_path=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if "hybrid" not in cfg["protocol"]["variants"]:
        raise ValueError("protocol.variants must include 'hybrid'")
    t_start = time.perf_counter()
    dump_config(cfg, out / "config.yaml")
    write_json({"python": sys.version.split()[0], "torch": torch.__version__, "pennylane": qml.__version__,
                "numpy": np.__version__, "platform": platform.platform()}, out / "versions.json")
    _log("Loading MNIST")
    datasets = build_datasets(cfg)
    d = cfg["data"]
    write_json({"seed": d["hw_subset_seed"], "per_class": d["hw_subset_per_class"],
                "indices": datasets["hw_indices"]}, out / "hw_subset.json")

    stage_a = _stage_a(cfg, out, datasets)

    seed = cfg["protocol"]["seeds"][0]
    model = load_run_model(cfg, out / "stage_a" / f"hybrid_seed{seed}")
    ctx = QuantumContext(model, cfg)
    calib = load_calibration(cfg["noise"]["calibration"])
    n = cfg["model"]["n_qubits"]
    layout = tuple(cfg["noise"]["layout"]) if cfg["noise"]["layout"] else choose_layout(calib, n)
    if len(layout) != n:
        raise ValueError(f"noise.layout has {len(layout)} qubits, the model has {n}")
    swaps = swaps_needed(calib, layout, cfg["model"]["entangler"])
    if swaps:
        raise ValueError(f"entangler '{cfg['model']['entangler']}' needs {swaps} SWAP-routed CNOTs on layout "
                         f"{list(layout)}; choose a chain entangler or another layout (Section 7.2)")
    xh, yh = datasets["test_hw"].tensors
    lim = cfg["eval"]["noisy_limit"] if cfg["eval"]["noisy_limit"] is not None else len(yh)
    x_noisy, y_noisy = xh[:lim], yh[:lim].numpy()
    noisy, state = _noisy(cfg, out, ctx, calib, layout, x_noisy, y_noisy)
    state["y"] = y_noisy

    stage_b = None
    if cfg["stage_b"]["enabled"]:
        m0_before = noisy["M0"]["accuracy"] if "M0" in noisy else None
        stage_b = _stage_b(cfg, out, model, datasets, calib, layout, x_noisy, y_noisy, m0_before)

    analysis = _analysis(cfg, out, ctx, calib, layout, datasets, state) if cfg["analysis"]["enabled"] else None

    summary = {"config_name": cfg["name"], "stage_a": stage_a, "noisy": noisy, "stage_b": stage_b,
               "analysis": analysis, "acceptance": _acceptance(cfg, stage_a, noisy),
               "calibration_synthetic": bool(calib.get("synthetic", False)),
               "seconds": time.perf_counter() - t_start}
    write_json(summary, out / "summary.json")
    write_report(summary, cfg, out / "report.md", config_path=config_path)
    _log(f"Done in {summary['seconds'] / 60:.1f} min. Report: {out / 'report.md'}")
    return summary

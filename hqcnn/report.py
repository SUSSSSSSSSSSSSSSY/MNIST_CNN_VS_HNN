"""report.md: a human-readable view of summary.json."""
import datetime


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}%"


def _num(x, fmt=".4f") -> str:
    return "n/a" if x is None else format(x, fmt)


def _pp(x) -> str:
    return "n/a" if x is None else f"{x:+.2f} pp"


def reduced_items(cfg: dict) -> list:
    """What makes this run smaller than the full protocol (empty list = full run)."""
    items = []
    for key in ("train_limit", "val_limit", "test_limit"):
        if cfg["data"][key] is not None:
            items.append(f"{key}={cfg['data'][key]}")
    if cfg["eval"]["noisy_limit"] is not None:
        items.append(f"noisy_limit={cfg['eval']['noisy_limit']}")
    if cfg["analysis"]["limit"] is not None:
        items.append(f"analysis limit={cfg['analysis']['limit']}")
    n_seeds = len(cfg["protocol"]["seeds"])
    if n_seeds < 3:
        items.append(f"{n_seeds} seed" + ("s" if n_seeds != 1 else ""))
    if cfg["train"]["epochs"] < 10:
        items.append(f"{cfg['train']['epochs']} epoch" + ("s" if cfg["train"]["epochs"] != 1 else ""))
    return items


def _table(header: list, rows: list) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def write_report(summary: dict, cfg: dict, path, config_path=None) -> None:
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    L = [f"# HQCNN-MNIST run report: {cfg['name']}", "",
         f"Generated {now} from `{config_path or 'defaults'}`.", ""]
    reduced = reduced_items(cfg)
    if reduced:
        L += [f"> **Reduced run.** This run uses a reduced protocol ({', '.join(reduced)}). "
              "Its numbers check that the pipeline works; they are not results.", ""]
    noisy = summary.get("noisy")
    if summary.get("calibration_synthetic"):
        name = noisy.get("calibration") if noisy else cfg["noise"]["calibration"]
        L += [f"> **Synthetic noise model.** Noise comes from the calibration snapshot `{name}`, which uses "
              "illustrative values, not a real device. Noisy-simulator numbers describe that model only.", ""]

    L += ["## Acceptance criteria", ""]
    L += _table(["Criterion", "Target", "Value", "Status"],
                [[a["criterion"], a["target"], a["value"], a["status"]] for a in summary["acceptance"]])

    a = summary["stage_a"]
    L += ["", "## Stage A: noiseless simulation", ""]
    L += _table(["Model", "Test accuracy (mean ± std)", "Seeds"],
                [[v, f"{t['mean'] * 100:.2f}% ± {t['std'] * 100:.2f}", t["n"]] for v, t in a["table"].items()])
    if a["mcnemar"]:
        L += ["", "McNemar's test, hybrid vs B0 on the test set:", ""]
        L += _table(["Seed", "b (hybrid right, B0 wrong)", "c (hybrid wrong, B0 right)", "p-value"],
                    [[m["seed"], m["b"], m["c"], f"{m['p_value']:.4f}"] for m in a["mcnemar"]])
    if a["ablations"]:
        L += ["", "Ablations (hybrid model, one setting changed):", ""]
        L += _table(["Ablation", "Value", "Seed", "Test accuracy"],
                    [[r["field"], r["value"], r["seed"], _pct(r["test_accuracy"])] for r in a["ablations"]])
    rep = a["reproducibility"]
    if rep:
        L += ["", f"Reproducibility: same-seed re-run gave {_pct(rep['first'])} and {_pct(rep['second'])} "
                  f"({rep['diff_pp']:.2f} pp apart)."]

    if noisy:
        sf = ", ".join(str(s) for s in cfg["eval"]["zne_scale_factors"])
        L += ["", "## Noisy simulation", "",
              f"Layout {noisy['layout']} (SWAPs needed: {noisy['swaps_needed']}), ESP {noisy['esp']:.4f}, "
              f"{noisy['shots']} shots per circuit, {noisy['n_images']} images from the hardware evaluation subset.",
              ""]
        rows = []
        for mode in ("noiseless", "M0", "M1", "M2"):
            if mode in noisy:
                m = noisy[mode]
                rows.append([mode, _pct(m["accuracy"]), f"{_pct(m['ci95'][0])} to {_pct(m['ci95'][1])}",
                             _num(m["macro_f1"]), _num(m["nll"]), _num(m["ece"])])
        L += _table(["Mode", "Accuracy", "95% CI", "Macro-F1", "NLL", "ECE"], rows)
        L += ["", "M0 is the raw noisy result, M1 adds readout-error mitigation, and M2 adds zero-noise "
                  f"extrapolation (gate folding with scale factors {sf}) on top of M1. "
                  "The noiseless row uses exact expectation values."]

    b = summary.get("stage_b")
    if b:
        n_img, n_ep = b["n_images_per_epoch"], b["epochs"]
        L += ["", "## Stage B: noise-aware fine-tuning", "",
              f"Fine-tuned on the noisy simulator with finite-shot parameter-shift gradients: "
              f"{n_img} image{'s' if n_img != 1 else ''} per epoch, {n_ep} epoch{'s' if n_ep != 1 else ''}, "
              f"{b['seconds'] / 60:.1f} min.", ""]
        L += _table(["", "Accuracy"], [["M0 before Stage B", _pct(b["M0_before"])],
                                       ["M0 after Stage B", _pct(b["M0_after"])],
                                       ["M1 after Stage B", _pct(b["M1_after"])]])

    an = summary.get("analysis")
    if an:
        L += ["", "## Section 9: error analysis", ""]
        res = an.get("residuals")
        if res:
            L += ["Expectation-value residuals (noisy M0 minus ideal) per qubit:", ""]
            L += _table(["Qubit", "Mean residual", "Variance"],
                        [[i, f"{m:+.4f}", f"{v:.4f}"] for i, (m, v) in enumerate(zip(res["mean"], res["var"]))])
        ca = an["channel_ablation"]
        L += ["", "Noise-channel ablation (exact expectations, one channel switched on at a time):", ""]
        L += _table(["Noise", "Accuracy", "Change vs ideal"],
                    [[k, _pct(v), _pp((v - ca["ideal"]) * 100)] for k, v in ca.items()])
        L += ["", "Per-gate sensitivity (extra depolarising noise on the CNOT at one chain position):", ""]
        L += _table(["Position", "p", "Accuracy", "Change vs all-channel noise"],
                    [[r["position"], r["p"], _pct(r["accuracy"]), _pp(r["delta"] * 100)] for r in an["per_gate"]])
        pq = an["per_qubit"]
        L += ["", "Per-qubit importance (accuracy change when that qubit's ⟨Z⟩ is set to 0):", ""]
        L += _table(["Qubit", "Ideal", "Noisy"],
                    [[i, _pp(a_ * 100), _pp(b_ * 100)] for i, (a_, b_) in enumerate(zip(pq["ideal"], pq["noisy"]))])
        lay = an["layouts"]
        L += ["", "Layout comparison:", ""]
        L += _table(["Layout", "ESP", "Cost", "Accuracy"],
                    [[r["layout"], f"{r['esp']:.4f}", f"{r['cost']:.4f}", _pct(r["accuracy"])] for r in lay["rows"]])
        reg = lay["regression"]
        if reg["slope"] is None:
            L += ["", "Regression of accuracy on ESP: not computed (needs at least 2 layouts whose ESP and "
                      "accuracy both vary)."]
        else:
            L += ["", f"Regression of accuracy on ESP: slope {reg['slope']:.3f}, intercept {reg['intercept']:.3f}, "
                      f"Pearson r {reg['r']:.3f} ({len(lay['rows'])} layouts)."]
        dr = an.get("drift")
        if dr:
            L += ["", f"Drift: `{dr['calibration_a']}` {_pct(dr['accuracy_a'])} vs `{dr['calibration_b']}` "
                      f"{_pct(dr['accuracy_b'])}, difference {_pp(dr['diff_pp'])} "
                      f"(95% CI {dr['ci95_pp'][0]:+.2f} to {dr['ci95_pp'][1]:+.2f} pp)."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT, TINY


@pytest.fixture(scope="module")
def pipeline_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("pipe") / "tiny"
    r = subprocess.run([sys.executable, "-m", "hqcnn", "pipeline", "--config", str(TINY), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out


def test_top_level_files(pipeline_out):
    for f in ("config.yaml", "versions.json", "hw_subset.json", "summary.json", "report.md",
              "noisy/raw_counts.json", "noisy/calibration.yaml", "noisy/circuit.qasm", "noisy/metrics.json",
              "stage_b/checkpoint.pt", "stage_b/history.json", "analysis/section9.json"):
        assert (pipeline_out / f).exists(), f
    v = json.loads((pipeline_out / "versions.json").read_text())
    assert {"python", "torch", "pennylane", "numpy", "platform"} <= set(v)
    hw = json.loads((pipeline_out / "hw_subset.json").read_text())
    assert hw["seed"] == 1234 and hw["per_class"] == 100 and len(hw["indices"]) == 1000


def test_stage_a_summary(pipeline_out):
    s = json.loads((pipeline_out / "summary.json").read_text())["stage_a"]
    assert sorted((r["variant"], r["seed"]) for r in s["runs"]) == [("B0", 0), ("hybrid", 0)]
    for r in s["runs"]:
        assert 0.0 <= r["test_accuracy"] <= 1.0 and (pipeline_out / r["run_dir"] / "metrics.json").exists()
    assert set(s["table"]) == {"hybrid", "B0"} and s["table"]["hybrid"]["n"] == 1 and s["table"]["hybrid"]["std"] == 0.0
    assert len(s["mcnemar"]) == 1 and {"seed", "b", "c", "p_value"} <= set(s["mcnemar"][0])
    assert [(a["field"], a["value"], a["seed"]) for a in s["ablations"]] == [("n_layers", 2, 0)]
    rep = s["reproducibility"]
    assert rep["diff_pp"] == pytest.approx(abs(rep["first"] - rep["second"]) * 100)


def test_noisy_summary(pipeline_out):
    n = json.loads((pipeline_out / "summary.json").read_text())["noisy"]
    assert n["layout"] == [5, 6, 7, 8] and n["swaps_needed"] == 0 and 0 < n["esp"] < 1
    assert n["n_images"] == 4 and n["shots"] == 64
    for mode in ("noiseless", "M0", "M1", "M2"):
        assert 0.0 <= n[mode]["accuracy"] <= 1.0
        lo, hi = n[mode]["ci95"]
        assert lo <= n[mode]["accuracy"] <= hi
    for key in ("macro_f1", "nll", "ece"):
        assert key in n["M0"]
    counts = json.loads((pipeline_out / "noisy" / "raw_counts.json").read_text())
    assert len(counts) == 4 and all(sum(c.values()) == 64 and all(len(k) == 4 for k in c) for c in counts)


def test_stage_b_and_analysis(pipeline_out):
    s = json.loads((pipeline_out / "summary.json").read_text())
    b = s["stage_b"]
    assert b["n_images_per_epoch"] == 1 and b["epochs"] == 1
    for key in ("M0_before", "M0_after", "M1_after"):
        assert 0.0 <= b[key] <= 1.0
    a = s["analysis"]
    assert json.loads((pipeline_out / "analysis" / "section9.json").read_text()) == a
    assert len(a["residuals"]["mean"]) == 4 and np.array(a["residuals"]["corr"]).shape == (4, 4)
    assert set(a["channel_ablation"]) == {"ideal", "all", "readout", "depol_1q", "depol_2q", "thermal"}
    assert [(r["position"], r["p"]) for r in a["per_gate"]] == [(0, 0.02), (1, 0.02), (2, 0.02)]
    assert all(r["delta"] == pytest.approx(r["accuracy"] - a["channel_ablation"]["all"]) for r in a["per_gate"])
    assert len(a["per_qubit"]["ideal"]) == 4 and len(a["per_qubit"]["noisy"]) == 4
    assert [r["layout"] for r in a["layouts"]["rows"]] == [[5, 6, 7, 8], [6, 7, 8, 9]]
    assert {"slope", "intercept", "r"} <= set(a["layouts"]["regression"])
    d = a["drift"]
    assert d["diff_pp"] == pytest.approx((d["accuracy_b"] - d["accuracy_a"]) * 100)
    assert d["ci95_pp"][0] <= d["diff_pp"] <= d["ci95_pp"][1]


def test_acceptance_and_report(pipeline_out):
    s = json.loads((pipeline_out / "summary.json").read_text())
    acc = s["acceptance"]
    assert [a["id"] for a in acc] == ["noiseless_vs_b0", "noisy_degradation", "hardware_agreement", "reproducibility"]
    assert all(a["status"] in ("met", "not met", "not evaluated") for a in acc)
    assert acc[2]["status"] == "not evaluated"
    rep = (pipeline_out / "report.md").read_text(encoding="utf-8")
    assert rep.startswith("# HQCNN-MNIST run report: tiny")
    for heading in ("## Acceptance criteria", "## Stage A: noiseless simulation", "## Noisy simulation",
                    "## Stage B: noise-aware fine-tuning", "## Section 9: error analysis"):
        assert heading in rep, heading
    assert "synthetic" in rep.lower() and "reduced run" in rep.lower()
    for a in acc:
        assert a["status"] in rep


def test_cli_train_with_set_override(tmp_path):
    out = tmp_path / "b2"
    r = subprocess.run([sys.executable, "-m", "hqcnn", "train", "--config", str(TINY), "--variant", "B2",
                        "--seed", "1", "--out", str(out), "--set", "train.batch_size=32"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    cfg = (out / "config.yaml").read_text()
    assert "batch_size: 32" in cfg and (out / "metrics.json").exists()

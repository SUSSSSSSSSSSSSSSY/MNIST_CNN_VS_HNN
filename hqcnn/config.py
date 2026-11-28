"""Run configuration: defaults (the full protocol), YAML loading, overrides and validation."""
import copy
import pathlib

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Identical to configs/full.yaml (the full HQCNN-MNIST v0.1 protocol).
DEFAULTS = {
    "name": "full",
    "seed": 0,
    "output_dir": "runs",
    "data": {
        "dir": "data",
        "split_seed": 0,
        "val_size": 6000,
        "train_limit": None,
        "val_limit": None,
        "test_limit": None,
        "hw_subset_per_class": 100,
        "hw_subset_seed": 1234,
    },
    "model": {
        "n_qubits": 8,
        "n_layers": 3,
        "entangler": "chain",
        "reupload": False,
        "quantum_init": "small",
        "encoder_hidden": 32,
        "dropout": 0.1,
    },
    "quantum": {"device": "default.qubit", "diff_method": "backprop"},
    "train": {
        "batch_size": 64,
        "epochs": 10,
        "patience": 3,
        "lr_classical": 0.001,
        "lr_quantum": 0.01,
        "lr_final_factor": 0.1,
        "grad_clip": 1.0,
        "num_threads": None,
    },
    "protocol": {
        "seeds": [0, 1, 2],
        "variants": ["hybrid", "B0", "B1", "B2"],
        "ablation_seeds": [0],
        "ablations": {
            "n_layers": [1, 2, 3, 5],
            "n_qubits": [4, 6, 8, 10],
            "entangler": ["chain", "ring", "all"],
            "reupload": [False, True],
        },
        "reproducibility_check": True,
    },
    "noise": {
        "calibration": "configs/calibration/synthetic_a.yaml",
        "layout": None,
        "channels": ["readout", "depol_1q", "depol_2q", "thermal"],
        "sim_seed": 0,
    },
    "eval": {
        "shots": 1024,
        "mitigation": ["M0", "M1", "M2"],
        "zne_scale_factors": [1, 3, 5],
        "noisy_limit": None,
    },
    "stage_b": {
        "enabled": True,
        "images_per_epoch": 100,
        "epochs": 1,
        "batch_size": 10,
        "shots": 1024,
        "lr_classical": 0.0001,
        "lr_quantum": 0.001,
    },
    "analysis": {
        "enabled": True,
        "limit": None,
        "per_gate_p": [0.005, 0.01, 0.02],
        "max_layouts": None,
        "drift_calibration": "configs/calibration/synthetic_b.yaml",
    },
    "acceptance": {
        "noiseless_vs_b0_pp": 0.5,
        "noisy_degradation_pp": 2.0,
        "reproducibility_pp": 0.1,
    },
}

ENTANGLERS = ("chain", "ring", "all")
VARIANTS = ("hybrid", "B0", "B1", "B2")
MITIGATIONS = ("M0", "M1", "M2")
CHANNELS = ("readout", "depol_1q", "depol_2q", "thermal")
ABLATION_FIELDS = ("n_layers", "n_qubits", "entangler", "reupload")
REPLACED_KEYS = {("protocol", "ablations")}  # dict values replaced wholesale, not merged


def resolve_path(p) -> pathlib.Path:
    """Absolute paths are returned unchanged; relative ones are taken from the project root."""
    p = pathlib.Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _merge(base: dict, new: dict, prefix=()) -> None:
    for key, value in new.items():
        where = ".".join(prefix + (str(key),))
        if key not in base:
            raise ValueError(f"unknown config key: {where}")
        if isinstance(base[key], dict) and prefix + (key,) not in REPLACED_KEYS:
            if not isinstance(value, dict):
                raise ValueError(f"config key {where} must be a mapping")
            _merge(base[key], value, prefix + (key,))
        else:
            base[key] = copy.deepcopy(value)


def _set_dotted(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"unknown config key: {dotted}")
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise ValueError(f"unknown config key: {dotted}")
    node[parts[-1]] = copy.deepcopy(value)


def _validate(cfg: dict) -> None:
    m = cfg["model"]
    if m["entangler"] not in ENTANGLERS:
        raise ValueError(f"model.entangler must be one of {ENTANGLERS}, got {m['entangler']!r}")
    if m["quantum_init"] not in ("small", "uniform"):
        raise ValueError(f"model.quantum_init must be 'small' or 'uniform', got {m['quantum_init']!r}")
    if not isinstance(m["n_qubits"], int) or m["n_qubits"] < 2:
        raise ValueError("model.n_qubits must be an integer >= 2")
    if not isinstance(m["n_layers"], int) or m["n_layers"] < 1:
        raise ValueError("model.n_layers must be an integer >= 1")
    bad = [v for v in cfg["protocol"]["variants"] if v not in VARIANTS]
    if bad:
        raise ValueError(f"unknown protocol.variants: {bad}")
    bad = [v for v in cfg["eval"]["mitigation"] if v not in MITIGATIONS]
    if bad:
        raise ValueError(f"unknown eval.mitigation: {bad}")
    bad = [v for v in cfg["noise"]["channels"] if v not in CHANNELS]
    if bad:
        raise ValueError(f"unknown noise.channels: {bad}")
    abl = cfg["protocol"]["ablations"]
    if not isinstance(abl, dict) or any(k not in ABLATION_FIELDS for k in abl):
        raise ValueError(f"protocol.ablations keys must be among {ABLATION_FIELDS}")
    sf = cfg["eval"]["zne_scale_factors"]
    if (not sf or sf[0] != 1 or any(not isinstance(s, int) or s < 1 or s % 2 == 0 for s in sf)):
        raise ValueError("eval.zne_scale_factors must be odd positive integers starting with 1")


def load_config(path=None, overrides=None) -> dict:
    """DEFAULTS, merged with the YAML file at ``path`` and then with dotted-key ``overrides``."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(resolve_path(path), encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _merge(cfg, data)
    for key, value in (overrides or {}).items():
        _set_dotted(cfg, key, value)
    _validate(cfg)
    return cfg


def dump_config(cfg: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

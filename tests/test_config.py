import pytest
import yaml

from conftest import ROOT, TINY


def test_full_config_matches_spec_and_defaults():
    from hqcnn.config import DEFAULTS, load_config

    full = load_config(ROOT / "configs" / "full.yaml")
    assert load_config() == DEFAULTS
    assert full == DEFAULTS
    assert full["model"] == {"n_qubits": 8, "n_layers": 3, "entangler": "chain", "reupload": False,
                             "quantum_init": "small", "encoder_hidden": 32, "dropout": 0.1}
    t = full["train"]
    assert (t["batch_size"], t["epochs"], t["patience"]) == (64, 10, 3)
    assert (t["lr_classical"], t["lr_quantum"], t["lr_final_factor"], t["grad_clip"]) == (0.001, 0.01, 0.1, 1.0)
    assert full["data"]["val_size"] == 6000 and full["data"]["hw_subset_per_class"] == 100
    assert full["protocol"]["seeds"] == [0, 1, 2]
    assert full["protocol"]["variants"] == ["hybrid", "B0", "B1", "B2"]
    assert full["protocol"]["ablations"] == {"n_layers": [1, 2, 3, 5], "n_qubits": [4, 6, 8, 10],
                                             "entangler": ["chain", "ring", "all"], "reupload": [False, True]}
    assert full["eval"]["shots"] == 1024 and full["eval"]["zne_scale_factors"] == [1, 3, 5]
    assert full["analysis"]["per_gate_p"] == [0.005, 0.01, 0.02]
    assert full["quantum"] == {"device": "default.qubit", "diff_method": "backprop"}


def test_quick_and_tiny_configs_load():
    from hqcnn.config import load_config

    quick = load_config(ROOT / "configs" / "quick.yaml")
    assert quick["model"]["n_qubits"] == 8 and quick["data"]["train_limit"] == 3000
    tiny = load_config(TINY)
    assert tiny["model"]["n_qubits"] == 4 and tiny["protocol"]["ablations"] == {"n_layers": [2]}


def test_overrides_use_dotted_keys_and_return_copies():
    from hqcnn.config import DEFAULTS, load_config

    cfg = load_config(TINY, overrides={"model.n_layers": 2, "train.epochs": 5})
    assert cfg["model"]["n_layers"] == 2 and cfg["train"]["epochs"] == 5
    cfg["model"]["n_qubits"] = 99
    assert DEFAULTS["model"]["n_qubits"] == 8
    assert load_config(TINY)["model"]["n_qubits"] == 4


@pytest.mark.parametrize("overrides", [
    {"model.entangler": "star"},
    {"model.quantum_init": "zeros"},
    {"model.n_qubits": 1},
    {"protocol.variants": ["hybrid", "B9"]},
    {"eval.mitigation": ["M3"]},
    {"noise.channels": ["crosstalk"]},
    {"model.colour": "red"},
    {"protocol.ablations": {"lr": [1, 2]}},
])
def test_invalid_values_raise(overrides):
    from hqcnn.config import load_config

    with pytest.raises(ValueError):
        load_config(TINY, overrides=overrides)


def test_unknown_key_in_file_raises(tmp_path):
    from hqcnn.config import load_config

    data = yaml.safe_load(TINY.read_text())
    data["train"]["momentum"] = 0.9
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_config(p)


def test_resolve_path_is_relative_to_project_root():
    from hqcnn.config import PROJECT_ROOT, resolve_path

    assert PROJECT_ROOT == ROOT
    assert resolve_path("configs/full.yaml") == ROOT / "configs" / "full.yaml"
    assert resolve_path(ROOT / "data") == ROOT / "data"

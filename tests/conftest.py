import pathlib
import sys
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
TINY = TESTS / "fixtures" / "tiny.yaml"
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

warnings.filterwarnings("ignore")


@pytest.fixture
def tiny_cfg():
    from hqcnn.config import load_config

    return load_config(TINY)


@pytest.fixture(scope="session")
def mnist_arrays():
    from hqcnn.data import load_mnist_arrays

    return load_mnist_arrays(ROOT / "data")

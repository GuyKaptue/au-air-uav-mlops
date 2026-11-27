import io
import json
import random

import numpy as np
import pytest

from uav_mlops.utils.logging import get_logger, setup_logging
from uav_mlops.utils.reproducibility import (
    environment_info,
    package_versions,
    seed_everything,
)


def test_setup_logging_plain_and_json():
    buf = io.StringIO()
    setup_logging("INFO", json_format=True, stream=buf)
    get_logger("unit").info("hello %s", "world")
    line = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert line["msg"] == "hello world" and line["level"] == "INFO"
    assert line["logger"] == "uav_mlops.unit"


def test_setup_logging_is_idempotent():
    buf = io.StringIO()
    setup_logging("INFO", stream=buf)
    setup_logging("INFO", stream=buf)
    get_logger("unit").info("once")
    assert buf.getvalue().count("once") == 1


def test_setup_logging_rejects_unknown_level():
    with pytest.raises(ValueError):
        setup_logging("LOUD")


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = (random.random(), float(np.random.rand()))
    seed_everything(123)
    b = (random.random(), float(np.random.rand()))
    assert a == b
    seed_everything(124)
    assert a != (random.random(), float(np.random.rand()))


def test_seed_everything_torch_reproducible():
    torch = pytest.importorskip("torch")
    seed_everything(5)
    x = torch.rand(4)
    seed_everything(5)
    assert torch.equal(x, torch.rand(4))


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_seed_everything_rejects_bad_seed(bad):
    with pytest.raises(ValueError):
        seed_everything(bad)


def test_environment_info_contents():
    info = environment_info()
    assert info["python"] and "packages" in info
    assert set(package_versions()) >= {"numpy", "onnxruntime"}

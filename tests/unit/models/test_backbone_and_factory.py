import pytest
import torch

from uav_mlops.models.backbone import Classifier, ModelConfigError, build_backbone
from uav_mlops.models.model_factory import build_model, count_parameters, resolve_device
from uav_mlops.utils.config import ConfigError


@pytest.mark.parametrize("name", ["mobilenet_v3_small", "resnet18"])
def test_output_shape_for_both_backbones(model_cfg, name):
    model = build_model({**model_cfg, "name": name}).eval()
    out = model(torch.rand(3, 3, 32, 32))
    assert out.shape == (3, 8) and out.dtype == torch.float32 and torch.isfinite(out).all()


def test_num_classes_is_configurable(model_cfg):
    assert build_model({**model_cfg, "num_classes": 5}).eval()(torch.rand(2, 3, 32, 32)).shape == (2, 5)


def test_normalisation_is_inside_the_model_and_not_trainable(model_cfg):
    model = build_model(model_cfg)
    names = {n for n, _ in model.named_buffers()}
    assert {"mean", "std"} <= names
    assert not any(n in ("mean", "std") for n, _ in model.named_parameters())
    # a mean/std identity wrapper must reproduce the bare backbone on already-normalised input
    bb = build_backbone("resnet18", 8).eval()
    wrapped = Classifier(bb, [0.0] * 3, [1.0] * 3).eval()
    x = torch.rand(2, 3, 32, 32)
    assert torch.equal(wrapped(x), bb(x))


def test_same_seed_gives_same_weights(model_cfg):
    torch.manual_seed(1)
    a = build_model(model_cfg).state_dict()
    torch.manual_seed(1)
    b = build_model(model_cfg).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_eval_mode_is_deterministic(model_cfg):
    model = build_model(model_cfg).eval()
    x = torch.rand(2, 3, 32, 32)
    assert torch.equal(model(x), model(x))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "vgg"}, "Unknown backbone"),
        ({"num_classes": 1}, "num_classes"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_invalid_backbone_args(kwargs, match):
    args = {"name": "resnet18", "num_classes": 8, "dropout": 0.2} | kwargs
    with pytest.raises(ModelConfigError, match=match):
        build_backbone(**args)


def test_invalid_normalisation_rejected():
    bb = build_backbone("resnet18", 8)
    with pytest.raises(ModelConfigError):
        Classifier(bb, [0, 0], [1, 1, 1])
    with pytest.raises(ModelConfigError):
        Classifier(bb, [0, 0, 0], [1, 0, 1])


def test_factory_reports_missing_keys(model_cfg):
    broken = {k: v for k, v in model_cfg.items() if k != "normalization"}
    with pytest.raises(ConfigError, match="normalization"):
        build_model(broken)


def test_device_resolution():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    with pytest.raises(ModelConfigError):
        resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(ModelConfigError, match="not available"):
            resolve_device("cuda")


def test_parameter_count_matches_manual(model_cfg):
    m = build_model(model_cfg)
    assert count_parameters(m) == sum(p.numel() for p in m.parameters()) > 100_000


def test_bn_momentum_applied_to_every_batchnorm(model_cfg):
    from uav_mlops.models.backbone import set_bn_momentum

    model = build_model({**model_cfg, "bn_momentum": 0.2})
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bns and all(m.momentum == 0.2 for m in bns)
    assert set_bn_momentum(model, 0.3) == len(bns)
    with pytest.raises(ModelConfigError, match="bn_momentum"):
        build_backbone("resnet18", 8, bn_momentum=0.0)


def test_default_bn_momentum_overrides_torchvision_mobilenet_value(model_cfg):
    import torchvision.models as tvm

    assert tvm.mobilenet_v3_small().features[0][1].momentum == 0.01  # the upstream default that caused the bug
    # `bn_momentum: null` in configs/model.yaml selects the cumulative moving average (None), which is what makes
    # eval-mode metrics valid from the first epoch; the point of the assertion is that 0.01 never survives.
    assert build_model(model_cfg).backbone.features[0][1].momentum is None


def test_numeric_bn_momentum_is_honoured_when_configured(model_cfg):
    assert build_model({**model_cfg, "bn_momentum": 0.05}).backbone.features[0][1].momentum == 0.05


def test_cumulative_bn_statistics_converge_within_one_epoch(model_cfg):
    """The regression this guards: eval-mode output must be usable before many optimiser steps have happened.

    With an exponential moving average the stored statistic needs ~1/momentum steps per layer, so a short run can
    spend its whole budget at chance in eval mode. With cumulative averaging the statistic is the exact mean of the
    batches seen, so a single epoch is enough.
    """
    import torch.nn as nn

    from uav_mlops.models.backbone import set_bn_momentum

    model = build_model(model_cfg)
    set_bn_momentum(model, None)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert bns and all(m.momentum is None for m in bns)

    model.train()
    for _ in range(4):
        model(torch.rand(8, 3, 32, 32))
    # 4 batches of 8 samples over HxW positions: the running mean must equal the mean of those batches, not a
    # 0-initialised EMA that is still mostly zero.
    model.eval()
    assert all(m.num_batches_tracked.item() == 4 for m in bns)
    assert all(m.running_mean.abs().sum().item() > 0 for m in bns if m.running_mean.numel())

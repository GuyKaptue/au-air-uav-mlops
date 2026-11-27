"""PyTorch -> ONNX export and structural validation of the resulting graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx
import torch

from uav_mlops.data.checksum import sha256_file
from uav_mlops.models.model_factory import build_model
from uav_mlops.training.checkpoint import load_checkpoint
from uav_mlops.utils.logging import get_logger

log = get_logger("export.export_onnx")


class ExportError(RuntimeError):
    """Export failed or the exported graph violates the I/O contract."""


def load_model_from_checkpoint(path: str | Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a verified checkpoint into an eval-mode model on CPU."""
    state = load_checkpoint(path, verify=True)
    model = build_model(state["model_config"])
    model.load_state_dict(state["model_state"])
    return model.eval(), state


def export_to_onnx(
    model: torch.nn.Module,
    out_path: str | Path,
    input_size: int,
    opset: int = 18,
    exporter: str = "dynamo",
    dynamic_batch: bool = True,
    input_name: str = "images",
    output_name: str = "logits",
) -> dict[str, Any]:
    """Export ``model`` (eval mode forced) and return an export record. Fails loudly; never falls back silently."""
    if exporter not in ("dynamo", "legacy"):
        raise ExportError(f"exporter must be 'dynamo' or 'legacy', got {exporter!r}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    example = torch.rand(2, 3, input_size, input_size)
    try:
        if exporter == "dynamo":
            kwargs: dict[str, Any] = {"dynamo": True, "external_data": False}
            if dynamic_batch:
                kwargs["dynamic_shapes"] = {"x": {0: torch.export.Dim("batch", min=1, max=4096)}}
        else:
            kwargs = {"dynamo": False}
            if dynamic_batch:
                kwargs["dynamic_axes"] = {input_name: {0: "batch"}, output_name: {0: "batch"}}
        torch.onnx.export(
            model,
            (example,),
            str(out),
            input_names=[input_name],
            output_names=[output_name],
            opset_version=opset,
            **kwargs,
        )
    except Exception as exc:  # exporter raises many unrelated types; wrap with context, keep the cause
        raise ExportError(f"ONNX export failed ({exporter}, opset {opset}): {exc}") from exc
    graph = validate_onnx(out, input_name, output_name, input_size, dynamic_batch)
    record = {
        "path": str(out),
        "sha256": sha256_file(out),
        "bytes": out.stat().st_size,
        "exporter": exporter,
        "opset_requested": opset,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "dynamic_batch": dynamic_batch,
        **graph,
    }
    log.info("Exported %s (%d bytes, opset %s)", out, record["bytes"], graph["opset_in_model"])
    return record


def _dims(value_info: onnx.ValueInfoProto) -> list[int | str | None]:
    out: list[int | str | None] = []
    for d in value_info.type.tensor_type.shape.dim:
        out.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or None))
    return out


def validate_onnx(
    path: str | Path, input_name: str, output_name: str, input_size: int, dynamic_batch: bool
) -> dict[str, Any]:
    """Run ``onnx.checker`` and verify names, dtypes, shapes and batch dynamism of the I/O contract."""
    p = Path(path)
    if not p.is_file():
        raise ExportError(f"ONNX file not found: {p}")
    try:
        model = onnx.load(str(p))
        onnx.checker.check_model(model, full_check=True)
    except Exception as exc:
        raise ExportError(f"onnx.checker rejected {p}: {exc}") from exc
    inputs = [i for i in model.graph.input if i.name not in {init.name for init in model.graph.initializer}]
    if [i.name for i in inputs] != [input_name] or [o.name for o in model.graph.output] != [output_name]:
        raise ExportError(
            f"I/O names {[i.name for i in inputs]} -> {[o.name for o in model.graph.output]} "
            f"differ from expected {input_name!r} -> {output_name!r}"
        )
    in_shape, out_shape = _dims(inputs[0]), _dims(model.graph.output[0])
    if inputs[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ExportError("input dtype is not float32")
    if in_shape[1:] != [3, input_size, input_size]:
        raise ExportError(f"input shape {in_shape} does not match (N, 3, {input_size}, {input_size})")
    is_dynamic = not isinstance(in_shape[0], int)
    if dynamic_batch != is_dynamic:
        raise ExportError(f"dynamic_batch={dynamic_batch} but exported batch dim is {in_shape[0]!r}")
    if is_dynamic and in_shape[0] != out_shape[0]:
        log.warning("input batch dim %r and output batch dim %r have different symbols", in_shape[0], out_shape[0])
    return {
        "input": {"name": input_name, "shape": in_shape},
        "output": {"name": output_name, "shape": out_shape},
        "opset_in_model": max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=None),
        "n_nodes": len(model.graph.node),
        "op_types": sorted({n.op_type for n in model.graph.node}),
    }

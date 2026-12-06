"""Convert PyTorch modules to Core ML .mlpackage files.

Handles deployment targets, precision settings, coremltools op workarounds, and
output paths. Model versioning and compute-unit selection (CPU/GPU/ANE) are
handled elsewhere.

Precisions:
  float16: Production target (Watch ANE).
  float32: CPU baseline for isolating fp16 precision loss from conversion bugs.
"""

from pathlib import Path

import coremltools
import torch
from coremltools.converters.mil import Builder as mil_builder
from coremltools.converters.mil import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.mil import types

from moonshine_coreml import REPOSITORY_ROOT

# Every version saves its packages in its own folder in here.
PACKAGES_ROOT_DIRECTORY = REPOSITORY_ROOT / "packages"
PRECISIONS = {"float16": coremltools.precision.FLOAT16, "float32": coremltools.precision.FLOAT32}
DEPLOYMENT_TARGET = coremltools.target.watchOS11


def package_path(models_directory: Path, model_name: str, precision_name: str) -> Path:
    """Model names are unique across directories, since the watch app bundles packages from several side by side."""
    return models_directory / f"{model_name}_{precision_name}.mlpackage"


def package_size_megabytes(path: Path) -> float:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 1e6


# coremltools 9.0 translates each PyTorch op into Core ML ops. These replace or add translations it gets wrong
# or lacks


# Below this, asinh is computed from its power series.
ASINH_SERIES_LIMIT = 0.5


@register_torch_op(override=True)
def asinh(context, node):
    """coremltools 9.0 translates asinh into a Core ML op that does not exist. 
    The naive formula, asinh(y) = log(y + sqrt(y^2 + 1)) is numerically unstable.

    Our formula: 
    if |y| >= ASINH_SERIES_LIMIT:
        asinh(y) = sign(y) * log(|y| + sqrt(y^2 + 1))
    if |y| < ASINH_SERIES_LIMIT:
        asinh(y) = y - y^3/6 + 3y^5/40 - 15y^7/336
    """
    values = _get_inputs(context, node, expected=1)[0]
    squares = mil_builder.mul(x=values, y=values)
    magnitudes = mil_builder.abs(x=values)

    square_root = mil_builder.sqrt(x=mil_builder.add(x=squares, y=1.0))
    log_magnitudes = mil_builder.log(x=mil_builder.add(x=magnitudes, y=square_root))
    log_formula = mil_builder.mul(x=mil_builder.sign(x=values), y=log_magnitudes)

    # y + y * (y^2 * (-1/6 + y^2 * (3/40 + y^2 * -15/336))): y is added last, so a tiny y passes through unchanged.
    correction = mil_builder.add(x=mil_builder.mul(x=squares, y=-15 / 336), y=3 / 40)
    correction = mil_builder.add(x=mil_builder.mul(x=squares, y=correction), y=-1 / 6)
    correction = mil_builder.mul(x=squares, y=correction)
    power_series = mil_builder.add(x=values, y=mil_builder.mul(x=values, y=correction))

    is_below_limit = mil_builder.less(x=magnitudes, y=ASINH_SERIES_LIMIT)
    context.add(mil_builder.select(cond=is_below_limit, a=power_series, b=log_formula, name=node.name))


@register_torch_op(override=True)
def silu(context, node):
    """Core ML's built-in silu op is inaccurate near 0 in float16 (silu(0) up to 1.7e-3 instead of 0 on the Neural
    Engine), which dropped the encoder's float16 frames as low as cosine 0.42 against PyTorch (WRITEUP.md, section 8).

    silu(x) = x * sigmoid(x) = (x/2) * (1 + tanh(x/2)), built from ops that stay accurate. With no sigmoid op in
    the graph, coremltools can't fold it back into the built-in silu.
    """
    values = _get_inputs(context, node, expected=1)[0]
    half_values = mil_builder.mul(x=values, y=0.5)
    one_plus_tanh = mil_builder.add(x=mil_builder.tanh(x=half_values), y=1.0)
    context.add(mil_builder.mul(x=half_values, y=one_plus_tanh, name=node.name))


@register_torch_op(torch_alias=["or"])
def bitwise_or(context, node):
    """coremltools 9.0 translates & on bool tensors but not |. HF's encoder window function uses both."""
    left, right = _get_inputs(context, node, expected=2)
    if not (types.is_bool(left.dtype) and types.is_bool(right.dtype)):
        raise NotImplementedError(f"| is only translated for bool tensors, got {left.dtype} and {right.dtype}")
    context.add(mil_builder.logical_or(x=left, y=right, name=node.name))


def convert_module(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    inputs: list[coremltools.TensorType],
    outputs: list[coremltools.TensorType],
    precision: coremltools.precision,
    states: list[coremltools.StateType] | None = None,
) -> coremltools.models.MLModel:
    """The same for every module: traces it on the example inputs and converts the trace. Every version's
    conversion calls this.

    states: the module's buffers that become Core ML state, by name. Their values aren't part of the package."""
    with torch.no_grad():
        traced_module = torch.jit.trace(module.eval(), example_inputs)
    return coremltools.convert(
        traced_module,
        inputs=inputs,
        outputs=outputs,
        states=states,
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )

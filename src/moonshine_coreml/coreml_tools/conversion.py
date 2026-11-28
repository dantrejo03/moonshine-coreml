"""Converting any PyTorch module to a Core ML .mlpackage: the deployment target, the precisions, the fixes to
coremltools' operation translations, and where packages are saved. Nothing here knows a model version.

Conversion has two steps. torch.jit.trace runs the module once on example inputs and records every tensor
operation it performs; Python control flow is not recorded, only the branch the example took. coremltools then
translates the recorded operations into Core ML operations, for a chosen precision and OS.

Precision is baked into the package:
  float16  what ships. The watch's Neural Engine computes only in float16.
  float32  a test instrument, run on the Mac's CPU. If it matches PyTorch, the conversion itself is right, so
           anything float16 then gets wrong is precision loss, not a conversion bug.
Which processors run a model (CPU, GPU, Neural Engine) is chosen when the package is loaded, not here.
"""

from pathlib import Path

import coremltools
import torch
from coremltools.converters.mil import Builder as mil_builder
from coremltools.converters.mil import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.mil import types

# Every version saves its packages in its own folder in here.
PACKAGES_ROOT_DIRECTORY = Path(__file__).resolve().parents[3] / "packages"
PRECISIONS = {"float16": coremltools.precision.FLOAT16, "float32": coremltools.precision.FLOAT32}
# watchOS 11 is the oldest OS we ship to. It decides which Core ML operations the converter may use.
DEPLOYMENT_TARGET = coremltools.target.watchOS11


def package_path(models_directory: Path, model_name: str, precision_name: str) -> Path:
    """Model names are unique across directories, since the watch app bundles packages from several side by side."""
    return models_directory / f"{model_name}_{precision_name}.mlpackage"


def package_size_megabytes(path: Path) -> float:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 1e6


# coremltools 9.0 translates each PyTorch op into Core ML ops. These replace or add translations it gets wrong
# or lacks. Each is registered under the PyTorch op's name, which is how coremltools finds it.


# Below this, asinh is computed from its power series.
ASINH_SERIES_LIMIT = 0.5


@register_torch_op(override=True)
def asinh(context, node):
    """coremltools 9.0 translates asinh into a Core ML op that does not exist. The embedder compresses every
    audio frame with asinh.

    From ASINH_SERIES_LIMIT up: asinh(y) = sign(y) * log(|y| + sqrt(y^2 + 1)). The textbook log(y + sqrt(y^2 + 1))
    subtracts two nearly equal numbers for negative y and loses precision in float16; working on |y| avoids that. Here
    y = k * normalized audio, with learned k = 0.645 and |normalized audio| <= sqrt(80), so |y| <= 5.8 and y^2 + 1 can't
    overflow float16.

    Below it: y - y^3/6 + 3y^5/40 - 15y^7/336, within 6e-5 of asinh. The log formula would add a small y to about 1,
    where float16 numbers are 0.001 apart, and so lose most of y: near-silent frames came out at cosine 0.987.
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
    Engine), which dropped the encoder's float16 frames to cosine 0.75 against PyTorch on silence.

    silu(x) = x * sigmoid(x) = (x/2) * (1 + tanh(x/2)), built from ops that stay accurate. With no sigmoid op in
    the graph, coremltools can't fold it back into the built-in silu. SiLU runs twice in the encoder's embedder
    and in every decoder MLP.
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

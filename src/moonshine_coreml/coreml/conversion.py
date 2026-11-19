"""Converts BaselineEncoder and BaselineDecoder to Core ML .mlpackage files.

    from moonshine_coreml.coreml.conversion import convert_encoder, encoder_package_path
    convert_encoder(baseline_encoder, coremltools.precision.FLOAT16).save(str(encoder_package_path("float16")))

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
import numpy
import torch
from coremltools.converters.mil import Builder as mil_builder
from coremltools.converters.mil import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.mil import types

from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT, BaselineDecoder
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT, FIXED_AUDIO_SAMPLE_COUNT, BaselineEncoder

BASELINE_MODELS_DIRECTORY = Path(__file__).resolve().parents[3] / "models" / "baseline"
PRECISIONS = {"float16": coremltools.precision.FLOAT16, "float32": coremltools.precision.FLOAT32}

# watchOS 11 is the oldest OS we ship to. It decides which Core ML operations the converter may use.
DEPLOYMENT_TARGET = coremltools.target.watchOS11
# Traced with several tokens so the causal mask between them is part of what gets recorded.
DECODER_TRACE_TOKEN_COUNT = 4


def encoder_package_path(precision_name: str) -> Path:
    return BASELINE_MODELS_DIRECTORY / f"encoder_{precision_name}.mlpackage"


def decoder_package_path(precision_name: str) -> Path:
    return BASELINE_MODELS_DIRECTORY / f"decoder_{precision_name}.mlpackage"


# coremltools 9.0 translates each PyTorch op into Core ML ops. These replace or add translations it gets wrong
# or lacks. Each is registered under the PyTorch op's name, which is how coremltools finds it.


@register_torch_op(override=True)
def asinh(context, node):
    """coremltools 9.0 translates asinh into a Core ML op that does not exist. The embedder compresses every
    audio frame with asinh.

    asinh(y) = sign(y) * log(|y| + sqrt(y^2 + 1)). The textbook log(y + sqrt(y^2 + 1)) subtracts two nearly equal
    numbers for negative y and loses precision in float16; working on |y| avoids that. Here y = k * normalized
    audio, with learned k = 0.645 and |normalized audio| <= sqrt(80), so |y| <= 5.8 and y^2 + 1 can't overflow
    float16.
    """
    values = _get_inputs(context, node, expected=1)[0]
    square_root = mil_builder.sqrt(x=mil_builder.add(x=mil_builder.mul(x=values, y=values), y=1.0))
    magnitude = mil_builder.log(x=mil_builder.add(x=mil_builder.abs(x=values), y=square_root))
    context.add(mil_builder.mul(x=mil_builder.sign(x=values), y=magnitude, name=node.name))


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


def convert_encoder(baseline_encoder: BaselineEncoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    # Half real audio, half padding: tracing records operations, not values, but this keeps the example realistic.
    example_audio_samples = torch.randn(1, FIXED_AUDIO_SAMPLE_COUNT) * 0.1
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    with torch.no_grad():
        traced_encoder = torch.jit.trace(baseline_encoder.eval(), (example_audio_samples, example_encoder_frame_mask))
    return coremltools.convert(
        traced_encoder,
        inputs=[
            coremltools.TensorType("audio_samples", shape=example_audio_samples.shape, dtype=numpy.float32),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("encoder_frames", dtype=numpy.float32)],
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )


def convert_decoder(baseline_decoder: BaselineDecoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    hidden_size = baseline_decoder.decoder.config.encoder_config.hidden_size
    example_token_ids = torch.ones(1, DECODER_TRACE_TOKEN_COUNT, dtype=torch.int32)
    example_encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size)
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    with torch.no_grad():
        traced_decoder = torch.jit.trace(
            baseline_decoder.eval(), (example_token_ids, example_encoder_frames, example_encoder_frame_mask)
        )
    return coremltools.convert(
        traced_decoder,
        inputs=[
            # The only flexible shape: the decoder gets every token so far, so its input grows each step.
            coremltools.TensorType(
                "token_ids",
                shape=(1, coremltools.RangeDim(lower_bound=1, upper_bound=MAX_DECODER_TOKEN_COUNT, default=1)),
                dtype=numpy.int32,
            ),
            coremltools.TensorType("encoder_frames", shape=example_encoder_frames.shape, dtype=numpy.float32),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("logits", dtype=numpy.float32)],
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )

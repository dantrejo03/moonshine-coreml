"""Converts the PyTorch modules to Core ML .mlpackage files: the baseline encoder and decoder, the cross-attention
cache builder and cached decoder, and the self-attention cached decoder.

    from moonshine_coreml.coreml.conversion import BASELINE_MODELS_DIRECTORY, convert_encoder, package_path
    convert_encoder(baseline_encoder, coremltools.precision.FLOAT16).save(
        str(package_path(BASELINE_MODELS_DIRECTORY, "encoder", "float16"))
    )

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

from moonshine_coreml.pytorch.cross_attention_cache import CrossAttentionCacheBuilder, CrossAttentionCachedDecoder
from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT, BaselineDecoder
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT, FIXED_AUDIO_SAMPLE_COUNT, BaselineEncoder
from moonshine_coreml.pytorch.self_attention_cache import SELF_ATTENTION_CACHE_SLOT_COUNT, SelfAttentionCachedDecoder

MODELS_DIRECTORY = Path(__file__).resolve().parents[3] / "models"
BASELINE_MODELS_DIRECTORY = MODELS_DIRECTORY / "baseline"
# Holds only the builder and the cached decoder: this pipeline's encoder is the baseline's package.
CROSS_ATTENTION_CACHE_MODELS_DIRECTORY = MODELS_DIRECTORY / "cross_attention_cache"
# Holds only the self-attention cached decoder: this pipeline's encoder and builder are the earlier stages' packages.
SELF_ATTENTION_CACHE_MODELS_DIRECTORY = MODELS_DIRECTORY / "self_attention_cache"
# Holds a builder and a self-attention cached decoder whose cross-attention cache rows are padded; the encoder is the
# baseline's package.
PADDED_CROSS_ATTENTION_MODELS_DIRECTORY = MODELS_DIRECTORY / "padded_cross_attention"
PRECISIONS = {"float16": coremltools.precision.FLOAT16, "float32": coremltools.precision.FLOAT32}
# The cross-attention keys and values pass from the builder to the decoder on every step, so they are handed over in
# the package's own precision. The float16 packages compute them in float16 anyway; float32 would double the size and
# add a conversion each way.
CROSS_ATTENTION_CACHE_DTYPE_BY_PRECISION = {
    coremltools.precision.FLOAT16: numpy.float16,
    coremltools.precision.FLOAT32: numpy.float32,
}

# watchOS 11 is the oldest OS we ship to. It decides which Core ML operations the converter may use.
DEPLOYMENT_TARGET = coremltools.target.watchOS11
# Traced with several tokens so the causal mask between them is part of what gets recorded.
DECODER_TRACE_TOKEN_COUNT = 4
# The self-attention cached decoder is traced at this position, so some slots are filled and some aren't.
SELF_ATTENTION_CACHED_DECODER_TRACE_POSITION = 3


def package_path(models_directory: Path, model_name: str, precision_name: str) -> Path:
    """Model names are unique across directories, since the watch app bundles packages from several side by side."""
    return models_directory / f"{model_name}_{precision_name}.mlpackage"


def package_size_megabytes(path: Path) -> float:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 1e6


def make_example_encoder_frame_mask() -> torch.Tensor:
    """Half real frames, half padding: tracing records operations, not values, but this keeps the example realistic."""
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    return example_encoder_frame_mask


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
    """The same for every module: traces it on the example inputs and converts the trace. The files in coreml/models/
    call this. The convert_ functions below, for stages 3 to 9, each have their own copy of these steps.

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


def convert_encoder(baseline_encoder: BaselineEncoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_audio_samples = torch.randn(1, FIXED_AUDIO_SAMPLE_COUNT) * 0.1
    example_encoder_frame_mask = make_example_encoder_frame_mask()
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
    example_encoder_frame_mask = make_example_encoder_frame_mask()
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


def convert_cross_attention_cache_builder(
    cross_attention_cache_builder: CrossAttentionCacheBuilder, precision: coremltools.precision
) -> coremltools.models.MLModel:
    hidden_size = cross_attention_cache_builder.decoder.config.encoder_config.hidden_size
    example_encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size)
    with torch.no_grad():
        traced_builder = torch.jit.trace(cross_attention_cache_builder.eval(), (example_encoder_frames,))
    cache_dtype = CROSS_ATTENTION_CACHE_DTYPE_BY_PRECISION[precision]
    return coremltools.convert(
        traced_builder,
        # float32, as the encoder package hands its frames over.
        inputs=[coremltools.TensorType("encoder_frames", shape=example_encoder_frames.shape, dtype=numpy.float32)],
        outputs=[
            coremltools.TensorType("cross_attention_keys", dtype=cache_dtype),
            coremltools.TensorType("cross_attention_values", dtype=cache_dtype),
        ],
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )


def convert_cross_attention_cached_decoder(
    cross_attention_cached_decoder: CrossAttentionCachedDecoder, precision: coremltools.precision
) -> coremltools.models.MLModel:
    decoder_layers = cross_attention_cached_decoder.decoder.layers
    cache_shape = (
        len(decoder_layers),
        decoder_layers[0].encoder_attn.config.num_key_value_heads,
        ENCODER_FRAME_COUNT,
        decoder_layers[0].encoder_attn.head_dim,
    )
    example_token_ids = torch.ones(1, DECODER_TRACE_TOKEN_COUNT, dtype=torch.int32)
    example_cross_attention_keys = torch.randn(cache_shape)
    example_cross_attention_values = torch.randn(cache_shape)
    example_encoder_frame_mask = make_example_encoder_frame_mask()
    with torch.no_grad():
        traced_decoder = torch.jit.trace(
            cross_attention_cached_decoder.eval(),
            (
                example_token_ids,
                example_cross_attention_keys,
                example_cross_attention_values,
                example_encoder_frame_mask,
            ),
        )
    cache_dtype = CROSS_ATTENTION_CACHE_DTYPE_BY_PRECISION[precision]
    return coremltools.convert(
        traced_decoder,
        inputs=[
            # Still the only flexible shape: without a self-attention cache, the decoder gets every token so far.
            coremltools.TensorType(
                "token_ids",
                shape=(1, coremltools.RangeDim(lower_bound=1, upper_bound=MAX_DECODER_TOKEN_COUNT, default=1)),
                dtype=numpy.int32,
            ),
            coremltools.TensorType("cross_attention_keys", shape=cache_shape, dtype=cache_dtype),
            coremltools.TensorType("cross_attention_values", shape=cache_shape, dtype=cache_dtype),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("logits", dtype=numpy.float32)],
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )


def convert_self_attention_cached_decoder(
    self_attention_cached_decoder: SelfAttentionCachedDecoder,
    precision: coremltools.precision,
    cross_attention_row_width: int | None = None,
) -> coremltools.models.MLModel:
    """Every input and output a fixed shape: one token per call, and caches with a slot for every position.
    cross_attention_row_width is the width of the cross-attention cache's rows, head_dim unless given
    (PADDED_CROSS_ATTENTION_ROW_WIDTH for PaddedCrossAttentionCacheBuilder's). The self-attention cache isn't padded."""
    decoder_layers = self_attention_cached_decoder.decoder.layers
    layer_count = len(decoder_layers)
    head_count = decoder_layers[0].encoder_attn.config.num_key_value_heads
    head_dim = decoder_layers[0].encoder_attn.head_dim
    cross_attention_cache_shape = (layer_count, head_count, ENCODER_FRAME_COUNT, cross_attention_row_width or head_dim)
    self_attention_cache_shape = (layer_count, head_count, SELF_ATTENTION_CACHE_SLOT_COUNT, head_dim)
    position = SELF_ATTENTION_CACHED_DECODER_TRACE_POSITION
    example_token_id = torch.ones(1, 1, dtype=torch.int32)
    example_position_one_hot = torch.zeros(1, SELF_ATTENTION_CACHE_SLOT_COUNT)
    example_position_one_hot[0, position] = 1
    example_self_attention_cache_mask = torch.zeros(1, SELF_ATTENTION_CACHE_SLOT_COUNT, dtype=torch.int32)
    example_self_attention_cache_mask[0, :position] = 1
    example_inputs = (
        example_token_id,
        example_position_one_hot,
        torch.randn(self_attention_cache_shape),
        torch.randn(self_attention_cache_shape),
        example_self_attention_cache_mask,
        torch.randn(cross_attention_cache_shape),
        torch.randn(cross_attention_cache_shape),
        make_example_encoder_frame_mask(),
    )
    with torch.no_grad():
        traced_decoder = torch.jit.trace(self_attention_cached_decoder.eval(), example_inputs)
    # The caches, the one-hot and the returned keys and values are in the package's precision, as stage 7's cache is.
    # The masks stay int32, as the encoder frame mask is.
    cache_dtype = CROSS_ATTENTION_CACHE_DTYPE_BY_PRECISION[precision]
    return coremltools.convert(
        traced_decoder,
        inputs=[
            coremltools.TensorType("token_id", shape=example_token_id.shape, dtype=numpy.int32),
            coremltools.TensorType("position_one_hot", shape=example_position_one_hot.shape, dtype=cache_dtype),
            coremltools.TensorType("self_attention_keys", shape=self_attention_cache_shape, dtype=cache_dtype),
            coremltools.TensorType("self_attention_values", shape=self_attention_cache_shape, dtype=cache_dtype),
            coremltools.TensorType(
                "self_attention_cache_mask", shape=example_self_attention_cache_mask.shape, dtype=numpy.int32
            ),
            coremltools.TensorType("cross_attention_keys", shape=cross_attention_cache_shape, dtype=cache_dtype),
            coremltools.TensorType("cross_attention_values", shape=cross_attention_cache_shape, dtype=cache_dtype),
            coremltools.TensorType("encoder_frame_mask", shape=(1, ENCODER_FRAME_COUNT), dtype=numpy.int32),
        ],
        outputs=[
            coremltools.TensorType("logits", dtype=numpy.float32),
            coremltools.TensorType("new_self_attention_keys", dtype=cache_dtype),
            coremltools.TensorType("new_self_attention_values", dtype=cache_dtype),
        ],
        compute_precision=precision,
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )

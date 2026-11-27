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

from moonshine_coreml.coreml_tools.conversion import DEPLOYMENT_TARGET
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
# The cross-attention keys and values pass from the builder to the decoder on every step, so they are handed over in
# the package's own precision. The float16 packages compute them in float16 anyway; float32 would double the size and
# add a conversion each way.
CROSS_ATTENTION_CACHE_DTYPE_BY_PRECISION = {
    coremltools.precision.FLOAT16: numpy.float16,
    coremltools.precision.FLOAT32: numpy.float32,
}

# Traced with several tokens so the causal mask between them is part of what gets recorded.
DECODER_TRACE_TOKEN_COUNT = 4
# The self-attention cached decoder is traced at this position, so some slots are filled and some aren't.
SELF_ATTENTION_CACHED_DECODER_TRACE_POSITION = 3


def make_example_encoder_frame_mask() -> torch.Tensor:
    """Half real frames, half padding: tracing records operations, not values, but this keeps the example realistic."""
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    return example_encoder_frame_mask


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

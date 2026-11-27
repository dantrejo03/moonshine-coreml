"""Each Core ML cross-attention cache builder package against the module it came from: CrossAttentionCacheBuilder, and
PaddedCrossAttentionCacheBuilder for the one whose rows are padded.

Both get identical inputs: HF's encoder output, padded to the fixed frame count, as the decoder tests use. Stage 7's
PyTorch tests proved the builder gives HF's cache exactly, so any difference here comes from conversion or precision.

    .venv/bin/python -m pytest tests/coreml/test_cross_attention_cache_builder.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.coreml.prediction import predict_cross_attention_cache
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)
CACHE_NAMES = ["keys", "values"]

# The encoder's bars, since a row here is the same kind of thing: one frame's 320 numbers, in one layer.
# float32 checks the conversion: stage 2's bar.
FLOAT32_MAX_ALLOWED_DIFFERENCE = 1e-3
# float16 measures precision loss, on every single row. Padding frames are held to it too: the decoder masks them out,
# but a NaN there would still leak through as NaN x 0 = NaN.
FLOAT16_MIN_ALLOWED_ROW_COSINE = 0.999


@dataclass(frozen=True)
class CacheComparison:
    """One signal's cache from a PyTorch builder and from each Core ML builder converted from it, on identical inputs.
    Each array is [layer_count, head_count, ENCODER_FRAME_COUNT, row width], float32 from PyTorch and the package's
    precision from Core ML."""

    pytorch_cache_by_name: dict[str, numpy.ndarray]
    coreml_cache_by_precision_and_name: dict[str, dict[str, numpy.ndarray]]
    real_frame_count: int


@pytest.fixture(scope="module")
def cache_comparison(
    cross_attention_cache_builder, coreml_cross_attention_cache_builders_by_precision, generate_reference
) -> CacheComparison:
    return compare_caches(
        cross_attention_cache_builder, coreml_cross_attention_cache_builders_by_precision, generate_reference
    )


@pytest.fixture(scope="module")
def padded_cache_comparison(
    padded_cross_attention_cache_builder, coreml_padded_cross_attention_cache_builders_by_precision, generate_reference
) -> CacheComparison:
    return compare_caches(
        padded_cross_attention_cache_builder, coreml_padded_cross_attention_cache_builders_by_precision, generate_reference
    )


def compare_caches(pytorch_builder, coreml_builders_by_precision, generate_reference) -> CacheComparison:
    encoder_frames = generate_reference.encoder_frames
    with torch.no_grad():
        pytorch_cache = [tensor.numpy() for tensor in pytorch_builder(encoder_frames)]
    coreml_cache_by_precision_and_name = {
        precision_name: dict(zip(CACHE_NAMES, predict_cross_attention_cache(coreml_builder, encoder_frames.numpy())))
        for precision_name, coreml_builder in coreml_builders_by_precision.items()
    }
    return CacheComparison(
        dict(zip(CACHE_NAMES, pytorch_cache)),
        coreml_cache_by_precision_and_name,
        int(generate_reference.encoder_frame_mask.sum()),
    )


def rows_per_layer_and_frame(cache: numpy.ndarray) -> numpy.ndarray:
    """[layer, head, frame, row width] → [layer, frame, head × row width], in float32: one row per layer and frame,
    compared as the encoder's frames are."""
    layer_count, head_count, frame_count, row_width = cache.shape
    return cache.astype(numpy.float32).transpose(0, 2, 1, 3).reshape(layer_count, frame_count, head_count * row_width)


@pytest.mark.parametrize("cache_name", CACHE_NAMES)
@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_cache_matches_cross_attention_cache_builder(cache_comparison, precision_name, cache_name, request):
    describe_and_check_cache(request.node.callspec.id, cache_comparison, precision_name, cache_name)


@pytest.mark.parametrize("cache_name", CACHE_NAMES)
@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_cache_matches_padded_cross_attention_cache_builder(padded_cache_comparison, precision_name, cache_name, request):
    describe_and_check_cache(request.node.callspec.id, padded_cache_comparison, precision_name, cache_name)


def describe_and_check_cache(
    label: str, cache_comparison: CacheComparison, precision_name: str, cache_name: str
) -> None:
    coreml_cache = cache_comparison.coreml_cache_by_precision_and_name[precision_name][cache_name]
    coreml_rows = rows_per_layer_and_frame(coreml_cache)
    pytorch_rows = rows_per_layer_and_frame(cache_comparison.pytorch_cache_by_name[cache_name])
    assert coreml_rows.shape == pytorch_rows.shape

    largest_difference = float(numpy.abs(coreml_rows - pytorch_rows).max())
    row_cosines = cosine_per_row(coreml_rows, pytorch_rows)
    worst_layer, worst_frame = numpy.unravel_index(numpy.argmin(row_cosines), row_cosines.shape)  # first NaN, if any
    worst_row_cosine = float(row_cosines[worst_layer, worst_frame])
    frame_kind = "real" if worst_frame < cache_comparison.real_frame_count else "padding"
    print(
        f"\n  {label}: max abs {largest_difference:.2e}, worst row cosine {worst_row_cosine:.6f} "
        f"at layer {worst_layer}, frame {worst_frame} ({frame_kind}; real frames end at "
        f"{cache_comparison.real_frame_count})"
    )

    # Both bars fail on a NaN or an infinity anywhere, so no separate finiteness check is needed: unlike the encoder's
    # bar, these cover padding frames too.
    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_DIFFERENCE
    else:
        assert worst_row_cosine >= FLOAT16_MIN_ALLOWED_ROW_COSINE

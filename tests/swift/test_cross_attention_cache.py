"""CrossAttentionCache.swift against make_cross_attention_cache, whose use in the decoder is tested against HF.

Swift and PyTorch both compute in float32, in different orders, and Swift rounds to float16 at the end. So the values
aren't bit for bit the same; the padding is.

    .venv/bin/python -m pytest tests/swift
"""

import numpy
import pytest
import torch
from torch.nn import functional

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.pytorch.models.v1.v1_support import (
    DECODER_FRAME_COUNT,
    HEAD_DIM,
    make_cross_attention_cache,
    prepare_decoder_inputs,
)

MIN_ALLOWED_COSINE = 0.99999
# A longer clip, then shorter ones: what it leaves behind must be gone.
REAL_FRAME_COUNTS = [DECODER_FRAME_COUNT, 65, 1, 290, 749, 480]


@pytest.fixture(scope="module")
def clips(reference_model_and_tokenizer) -> list[numpy.ndarray]:
    """Frames with positions, [real frame count, 320]."""
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    encoder_frames = [torch.randn(1, frame_count, 320, generator=generator) for frame_count in REAL_FRAME_COUNTS]
    return [
        prepare_decoder_inputs(model, frames).positioned_encoder_frames[0, : frames.shape[1]].numpy()
        for frames in encoder_frames
    ]


@pytest.fixture(scope="module")
def caches(swift_programs, clips, tmp_path_factory):
    return swift_programs.fill_cross_attention_cache(clips, tmp_path_factory.mktemp("cross_attention_cache"))


@pytest.mark.parametrize("clip_index", range(len(REAL_FRAME_COUNTS)), ids=map(str, REAL_FRAME_COUNTS))
def test_keys_and_values_match_pytorch(reference_model_and_tokenizer, clips, caches, clip_index):
    model, _ = reference_model_and_tokenizer
    real_frame_count = REAL_FRAME_COUNTS[clip_index]
    padded_frames = functional.pad(
        torch.from_numpy(clips[clip_index])[None], (0, 0, 0, DECODER_FRAME_COUNT - real_frame_count)
    )
    with torch.no_grad():
        expected_cache = make_cross_attention_cache(model, padded_frames)
    for name, swift_rows, expected_rows in zip(("keys", "values"), caches[clip_index], expected_cache, strict=True):
        expected_rows = expected_rows.numpy()
        assert (swift_rows[:, :, real_frame_count:].view(numpy.uint16) == 0).all(), f"{name}: rows after the clip"
        assert (swift_rows[..., HEAD_DIM:].view(numpy.uint16) == 0).all(), f"{name}: the rows' padding"
        swift_rows, expected_rows = (
            rows[:, :, :real_frame_count, :HEAD_DIM] for rows in (swift_rows, expected_rows)
        )
        worst_cosine = cosine_per_row(swift_rows, expected_rows).min()
        largest_difference = numpy.abs(swift_rows - expected_rows.astype(numpy.float16)).max()
        print(f"\n  {real_frame_count} frames, {name}: worst cosine {worst_cosine:.8f}, max abs {largest_difference:.2e}")
        assert worst_cosine >= MIN_ALLOWED_COSINE

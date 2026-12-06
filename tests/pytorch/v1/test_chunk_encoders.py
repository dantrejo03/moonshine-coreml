"""V1's chunked encoders. OverlappingChunkEncoder, which overlaps its chunks, against Encoder, which takes the whole clip
at once and which test_correctness.py, in this folder, checks against HF. Then CachedChunkEncoder against
OverlappingChunkEncoder.

Every real frame is compared, so a frame kept from the wrong chunk, or one that couldn't see all its neighbours, shows.
The clips whose lengths are around where a chunk ends or begins are noise: only their number of frames matters.

    .venv/bin/python -m pytest tests/pytorch/v1/test_chunk_encoders.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import pytest
import torch

from moonshine_coreml.versions.v1.pytorch_support import (
    AUDIO_FRAMES_PER_ENCODER_FRAME,
    AUDIO_FRAME_COUNT,
    DISALLOWED_SCORE,
    ENCODER_FRAME_COUNT,
    make_first_state,
    make_key_mask,
    plan_chunks,
    prepare_encoder_inputs,
)
from moonshine_coreml.versions.v1.pytorch import (
    CachedChunkEncoder,
    Embedder,
    Encoder,
    OverlappingChunkEncoder,
    encode_with_cache,
    encode_with_overlap,
)

# Both are float32, so they differ by rounding only: the operations are the same, in a different order.
MAX_ALLOWED_DIFFERENCE = 1e-4

# 1 frame, both sides of where each encoder's first three chunks end or start keeping, and the most there can be.
BOUNDARY_FRAME_COUNTS = [
    *[1, 2, 16, 17, 239, 240, 241, 255, 256, 257],
    *[380, 381, 382, 396, 397, 398, 537, 538, 539],  # overlap: chunks 2 and 3
    *[479, 480, 481, 495, 496, 497, 735, 736, 737],  # cache: chunks 2 and 3
    *[ENCODER_FRAME_COUNT - 1, ENCODER_FRAME_COUNT],
]


@dataclass(frozen=True)
class EncoderInput:
    channels_first_audio_frames: torch.Tensor  # [1, 80, 1, AUDIO_FRAME_COUNT]
    real_frame_count: int
    whole_clip_frames: torch.Tensor  # Encoder's real frames, [1, 320, 1, real_frame_count]


@pytest.fixture(scope="module")
def embedder_v1(reference_model_and_tokenizer) -> Embedder:
    return Embedder(reference_model_and_tokenizer[0]).eval()


@pytest.fixture(scope="module")
def whole_recording_encoder(reference_model_and_tokenizer) -> Encoder:
    return Encoder(reference_model_and_tokenizer[0]).eval()


@pytest.fixture(scope="module")
def overlapping_chunk_encoder(reference_model_and_tokenizer) -> OverlappingChunkEncoder:
    return OverlappingChunkEncoder(reference_model_and_tokenizer[0]).eval()


@pytest.fixture(scope="module")
def cached_chunk_encoder(reference_model_and_tokenizer) -> CachedChunkEncoder:
    return CachedChunkEncoder(reference_model_and_tokenizer[0]).eval()


def make_encoder_input(
    whole_recording_encoder: Encoder, normalized_audio_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
) -> EncoderInput:
    real_frame_count = int(encoder_frame_mask.sum())
    with torch.no_grad():
        whole_clip_frames = whole_recording_encoder(normalized_audio_frames, encoder_frame_mask)[:, :real_frame_count]
    return EncoderInput(
        normalized_audio_frames.transpose(1, 2).unsqueeze(2),
        real_frame_count,
        whole_clip_frames.transpose(1, 2).unsqueeze(2),
    )


@pytest.fixture(scope="module")
def signal_input(embedder_v1, whole_recording_encoder, test_audio_samples) -> EncoderInput:
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        normalized_audio_frames = embedder_v1(audio_input)
    return make_encoder_input(whole_recording_encoder, normalized_audio_frames, encoder_frame_mask)


@pytest.fixture(scope="module", params=BOUNDARY_FRAME_COUNTS)
def boundary_input(whole_recording_encoder, request) -> EncoderInput:
    """Noise of exactly this many encoder frames."""
    real_frame_count = request.param
    audio_frames = torch.zeros(1, AUDIO_FRAME_COUNT, 80)
    real_audio_frame_count = real_frame_count * AUDIO_FRAMES_PER_ENCODER_FRAME
    generator = torch.Generator().manual_seed(0)
    audio_frames[:, :real_audio_frame_count] = torch.randn(1, real_audio_frame_count, 80, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < real_frame_count).to(torch.int32)
    return make_encoder_input(whole_recording_encoder, audio_frames, encoder_frame_mask)


def check_frames_match(label: str, frames: torch.Tensor, expected_frames: torch.Tensor) -> None:
    assert frames.shape == expected_frames.shape
    assert torch.isfinite(frames).all()
    largest_difference = float((frames - expected_frames).abs().max())
    print(f"\n  {label}: {frames.shape[3]} frames, max abs {largest_difference:.2e}")
    assert largest_difference <= MAX_ALLOWED_DIFFERENCE


def test_overlap_matches_the_whole_clip_encoder(overlapping_chunk_encoder, signal_input, request):
    with torch.no_grad():
        frames = encode_with_overlap(
            overlapping_chunk_encoder, signal_input.channels_first_audio_frames, signal_input.real_frame_count
        )
    check_frames_match(request.node.callspec.id, frames, signal_input.whole_clip_frames)


def test_overlap_matches_the_whole_clip_encoder_at_chunk_boundaries(overlapping_chunk_encoder, boundary_input, request):
    with torch.no_grad():
        frames = encode_with_overlap(
            overlapping_chunk_encoder, boundary_input.channels_first_audio_frames, boundary_input.real_frame_count
        )
    check_frames_match(request.node.callspec.id, frames, boundary_input.whole_clip_frames)


def check_cache_matches_overlap(
    label: str,
    cached_chunk_encoder: CachedChunkEncoder,
    overlapping_chunk_encoder: OverlappingChunkEncoder,
    encoder_input: EncoderInput,
) -> None:
    arguments = (encoder_input.channels_first_audio_frames, encoder_input.real_frame_count)
    with torch.no_grad():
        cached_frames = encode_with_cache(cached_chunk_encoder, *arguments)
        overlap_frames = encode_with_overlap(overlapping_chunk_encoder, *arguments)
    check_frames_match(label, cached_frames, overlap_frames)


def test_cache_matches_overlap(cached_chunk_encoder, overlapping_chunk_encoder, signal_input, request):
    check_cache_matches_overlap(request.node.callspec.id, cached_chunk_encoder, overlapping_chunk_encoder, signal_input)


def test_cache_matches_overlap_at_chunk_boundaries(
    cached_chunk_encoder, overlapping_chunk_encoder, boundary_input, request
):
    check_cache_matches_overlap(
        request.node.callspec.id, cached_chunk_encoder, overlapping_chunk_encoder, boundary_input
    )


def test_state_keeps_its_size_and_is_replaced(cached_chunk_encoder):
    generator = torch.Generator().manual_seed(0)
    state = make_first_state()
    key_mask = torch.zeros(1, 272, 1, 1)
    for _ in range(3):
        with torch.no_grad():
            _, *new_state = cached_chunk_encoder(torch.randn(1, 80, 1, 1024, generator=generator), key_mask, *state)
        expected_shapes = [(1, 320, 1, 4), (1, 640, 1, 4), (6, 320, 1, 16), (6, 320, 1, 16)]
        assert [tuple(part.shape) for part in new_state] == expected_shapes
        assert not any(torch.equal(new_part, part) for new_part, part in zip(new_state, state, strict=True))
        state = new_state


def test_the_empty_cache_is_hidden_from_the_first_chunk(cached_chunk_encoder):
    # Whatever is in the keys and values when a clip starts, the first chunk's frames don't change.
    generator = torch.Generator().manual_seed(0)
    audio_frames = torch.randn(1, 80, 1, 1024, generator=generator)
    key_mask = torch.cat([torch.full((1, 16, 1, 1), DISALLOWED_SCORE), make_key_mask(256)], dim=1)
    first_state = make_first_state()
    garbage_state = first_state._replace(
        keys=torch.randn(6, 320, 1, 16, generator=generator), values=torch.randn(6, 320, 1, 16, generator=generator)
    )
    with torch.no_grad():
        frames, *_ = cached_chunk_encoder(audio_frames, key_mask, *first_state)
        frames_after_garbage, *_ = cached_chunk_encoder(audio_frames, key_mask, *garbage_state)
    assert torch.equal(frames, frames_after_garbage)


@pytest.mark.parametrize(
    ("real_frame_count", "expected_chunks"),
    [
        (65, [(0, 0, 65)]),
        (256, [(0, 0, 256)]),
        (257, [(0, 0, 240), (141, 240, 257)]),
        (500, [(0, 0, 240), (141, 240, 381), (282, 381, 500)]),
    ],
)
def test_overlapping_chunk_plan(real_frame_count, expected_chunks):
    assert plan_chunks(real_frame_count, overlap_frame_count=99) == expected_chunks


@pytest.mark.parametrize(
    ("real_frame_count", "expected_chunks"),
    [
        (256, [(0, 0, 256)]),
        (257, [(0, 0, 240), (240, 240, 257)]),
        (500, [(0, 0, 240), (240, 240, 480), (480, 480, 500)]),
    ],
)
def test_cached_chunk_plan(real_frame_count, expected_chunks):
    assert plan_chunks(real_frame_count, overlap_frame_count=0) == expected_chunks


def test_a_clip_without_frames_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        plan_chunks(0, overlap_frame_count=99)

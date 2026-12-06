"""The baseline's Core ML encoder packages against BaselineEncoder, the PyTorch module it was converted from.

Both get identical inputs: the clip zero-padded to 35 s and the frame mask from prepare_encoder_inputs.
tests/pytorch/baseline/test_correctness.py proved BaselineEncoder matches HF, so any difference here comes from
conversion or precision.

    .venv/bin/python -m pytest tests/coreml/baseline/test_encoder.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.versions.baseline.coreml import predict_encoder_frames
from moonshine_coreml.versions.baseline.pytorch import ENCODER_FRAME_COUNT, FIXED_AUDIO_SECONDS, prepare_encoder_inputs

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)
ENCODER_FRAME_SECONDS = FIXED_AUDIO_SECONDS / ENCODER_FRAME_COUNT  # 20 ms

# float32 checks the conversion, so it gets the PyTorch tests' bar: float32 rounding gives differences around 1e-5.
FLOAT32_MAX_ALLOWED_FRAME_DIFFERENCE = 1e-3
# float16 measures precision loss. A starting bar, from ~/moonshine-coreml-conversion's whole-clip bar, applied here to
# every single frame: a whole-clip cosine is dominated by loud speech and can hide a few bad quiet frames.
FLOAT16_MIN_ALLOWED_FRAME_COSINE = 0.999


@dataclass(frozen=True)
class EncoderComparison:
    """One signal through BaselineEncoder and through each Core ML encoder, on identical inputs."""

    baseline_frames: numpy.ndarray  # float32 [1, ENCODER_FRAME_COUNT, 320]
    coreml_frames_by_precision: dict[str, numpy.ndarray]  # each float32 [1, ENCODER_FRAME_COUNT, 320]
    real_frame_count: int  # frames the mask marks as real; the rest are padding, ignored by the decoder


@pytest.fixture(scope="module")
def encoder_comparison(baseline_encoder, coreml_encoders_by_precision, test_audio_samples) -> EncoderComparison:
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        baseline_frames = baseline_encoder(audio_input, encoder_frame_mask).numpy()
    coreml_frames_by_precision = {
        precision_name: predict_encoder_frames(coreml_encoder, audio_input.numpy(), encoder_frame_mask.numpy())
        for precision_name, coreml_encoder in coreml_encoders_by_precision.items()
    }
    return EncoderComparison(baseline_frames, coreml_frames_by_precision, int(encoder_frame_mask.sum()))


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_real_frames_match_baseline_encoder(encoder_comparison, precision_name, request):
    real_frame_count = encoder_comparison.real_frame_count
    coreml_frames = encoder_comparison.coreml_frames_by_precision[precision_name][0, :real_frame_count]
    baseline_frames = encoder_comparison.baseline_frames[0, :real_frame_count]

    largest_difference = float(numpy.abs(coreml_frames - baseline_frames).max())
    whole_clip_cosine = float(cosine_per_row(coreml_frames.ravel(), baseline_frames.ravel()))
    frame_cosines = cosine_per_row(coreml_frames, baseline_frames)
    worst_frame_index = int(numpy.argmin(frame_cosines))  # the first NaN, if there is one
    worst_frame_cosine = float(frame_cosines[worst_frame_index])
    print(
        f"\n  {request.node.callspec.id}: {real_frame_count} real frames, max abs {largest_difference:.2e}, "
        f"whole-clip cosine {whole_clip_cosine:.6f}, worst frame cosine {worst_frame_cosine:.6f} "
        f"at {worst_frame_index * ENCODER_FRAME_SECONDS:.2f} s"
    )

    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_FRAME_DIFFERENCE
    else:
        assert worst_frame_cosine >= FLOAT16_MIN_ALLOWED_FRAME_COSINE


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_every_frame_is_finite(encoder_comparison, precision_name):
    # Padding frames too. A padding frame far past the clip has no real frame in its attention window, so its whole
    # attention row is masked. PyTorch returns finite values there; Core ML might not. The decoder masks padding
    # frames out of cross-attention, but a NaN there would still leak through as NaN x 0 = NaN.
    frames = encoder_comparison.coreml_frames_by_precision[precision_name][0]
    non_finite_frame_indices = numpy.flatnonzero(~numpy.isfinite(frames).all(axis=-1))
    assert non_finite_frame_indices.size == 0, (
        f"{non_finite_frame_indices.size} frames are not finite, the first at frame {non_finite_frame_indices[0]} "
        f"(real frames end at {encoder_comparison.real_frame_count})"
    )

"""swift/EmbedderAccelerate.swift against V1's float32 Core ML embedder, which tests/coreml/models checks against PyTorch.

Both get the same clip. Core ML's is zero-padded to 35 s by prepare_encoder_inputs; Swift gets it as it is and does its
own padding.

    .venv/bin/python -m pytest tests/accelerate -s   # -s prints each signal's numbers
"""

import subprocess

import coremltools
import numpy
import pytest
import torch

from moonshine_coreml.comparison import cosine_per_row
from moonshine_coreml.coreml.models.v1 import (
    EMBEDDER_PACKAGE_NAME,
    load_v1_package,
    predict_normalized_audio_frames,
)
from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.pytorch.models.baseline import FIXED_AUDIO_SAMPLE_COUNT, prepare_encoder_inputs

# The Core ML package's own asinh replacement is up to 6e-5 from asinh, so the bar can't go much lower.
MAX_ALLOWED_DIFFERENCE = 1e-4
MIN_ALLOWED_COSINE = 0.99999


@pytest.fixture(scope="session")
def embedder_coreml() -> coremltools.models.MLModel:
    return load_v1_package(EMBEDDER_PACKAGE_NAME, "float32")


def check_frames_match(label: str, accelerate_frames: numpy.ndarray, coreml_frames: numpy.ndarray) -> None:
    assert numpy.isfinite(accelerate_frames).all()
    # Silent frames, padding included, are exactly zero, so they have no direction to compare.
    is_silent_frame = (coreml_frames == 0).all(axis=-1)
    assert (accelerate_frames[is_silent_frame] == 0).all()
    largest_difference = float(numpy.abs(accelerate_frames - coreml_frames).max())
    message = f"\n  {label}: {(~is_silent_frame).sum()} non-silent frames, max abs {largest_difference:.2e}"
    if is_silent_frame.all():
        print(message)
    else:
        worst_cosine = cosine_per_row(accelerate_frames[~is_silent_frame], coreml_frames[~is_silent_frame]).min()
        print(f"{message}, worst cosine {worst_cosine:.9f}")
        assert worst_cosine >= MIN_ALLOWED_COSINE
    assert largest_difference <= MAX_ALLOWED_DIFFERENCE


def test_matches_embedder_coreml(accelerate_programs, embedder_coreml, test_audio_samples, tmp_path, request):
    audio_input, _ = prepare_encoder_inputs(test_audio_samples)
    coreml_frames = predict_normalized_audio_frames(embedder_coreml, audio_input.numpy())[0]
    accelerate_frames = accelerate_programs.embed(test_audio_samples, tmp_path / "frames.f32").normalized_audio_frames
    check_frames_match(request.node.callspec.id, accelerate_frames, coreml_frames)


def make_noise(sample_count: int) -> numpy.ndarray:
    noise = numpy.random.default_rng(seed=0).standard_normal(sample_count) * 0.1
    return noise.astype(numpy.float32)


def test_matches_embedder_coreml_at_exactly_35_seconds(accelerate_programs, embedder_coreml, tmp_path):
    audio_samples = make_noise(FIXED_AUDIO_SAMPLE_COUNT)
    coreml_frames = predict_normalized_audio_frames(embedder_coreml, audio_samples[None])[0]
    accelerate_frames = accelerate_programs.embed(audio_samples, tmp_path / "frames.f32").normalized_audio_frames
    check_frames_match("exactly 35 s", accelerate_frames, coreml_frames)


@pytest.mark.parametrize("extra_sample_count", [1, 16_000], ids=["1 sample over", "1 s over"])
def test_audio_past_35_seconds_throws(accelerate_programs, tmp_path, extra_sample_count):
    audio_samples = make_noise(FIXED_AUDIO_SAMPLE_COUNT + extra_sample_count)
    with pytest.raises(subprocess.CalledProcessError) as raised:
        accelerate_programs.embed(audio_samples, tmp_path / "frames.f32")
    assert raised.value.returncode == 1
    assert f"AudioTooLongError: audio has {len(audio_samples)} samples" in raised.value.stderr
    assert not (tmp_path / "frames.f32").exists()


def test_asinh_input_scale_is_the_models(accelerate_programs, reference_model_and_tokenizer, tmp_path):
    model, _ = reference_model_and_tokenizer
    models_scale = torch.exp(model.model.encoder.embedder.comp.log_k).item()
    swift_scale = accelerate_programs.embed(numpy.zeros(SAMPLES_PER_FRAME), tmp_path / "frames.f32").asinh_input_scale
    assert numpy.float32(swift_scale) == numpy.float32(models_scale)

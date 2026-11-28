"""swift/Transcription/V1/AudioFrameReformatter.swift against numpy's transpose and float16 rounding, bit for bit.

It only moves and rounds values, so unlike the embedder's test there is no tolerance.

    .venv/bin/python -m pytest tests/swift
"""

import numpy

from moonshine_coreml.reference.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.versions.v1.pytorch_support import AUDIO_FRAME_COUNT


def check_reformatted_exactly(reformatted_frames: numpy.ndarray, normalized_audio_frames: numpy.ndarray) -> None:
    expected_frames = normalized_audio_frames.T.astype(numpy.float16)[None, :, None, :]
    assert reformatted_frames.shape == expected_frames.shape == (1, 80, 1, 7000)
    # As bits, so 0 and -0 count as different.
    assert numpy.array_equal(reformatted_frames.view(numpy.uint16), expected_frames.view(numpy.uint16))


def test_embedder_frames_are_transposed_and_rounded_exactly(swift_programs, test_audio_samples, tmp_path):
    normalized_audio_frames = swift_programs.embed(test_audio_samples, tmp_path / "frames.f32")
    normalized_audio_frames = normalized_audio_frames.normalized_audio_frames
    reformatted_frames = swift_programs.reformat(normalized_audio_frames, tmp_path / "reformatted.f16")
    check_reformatted_exactly(reformatted_frames, normalized_audio_frames)


def test_every_size_of_value_is_rounded_exactly(swift_programs, tmp_path):
    # From float16's smallest (6e-8) and below up to 2.5, the largest the embedder gives, in both signs. Near 0 is where
    # float16 runs out of digits.
    random_number_generator = numpy.random.default_rng(seed=0)
    shape = (AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
    magnitudes = 10 ** random_number_generator.uniform(-9, numpy.log10(2.5), shape)
    signs = random_number_generator.choice([-1, 1], shape)
    values = (magnitudes * signs).astype(numpy.float32)
    values[0, :2] = [0.0, -0.0]
    check_reformatted_exactly(swift_programs.reformat(values, tmp_path / "reformatted.f16"), values)

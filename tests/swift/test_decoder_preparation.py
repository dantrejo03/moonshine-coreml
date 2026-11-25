"""DecoderPreparation.swift against the frames HF's own cross-attention receives, bit for bit.

It adds float32 numbers, then pads and rounds them to float16, so there is no tolerance. HF gets the real frames without
padding.

    .venv/bin/python -m pytest tests/swift
"""

import subprocess

import numpy
import pytest
import torch

from moonshine_coreml.coreml.models.v1_stateful import DECODER_TABLES_DIRECTORY
from moonshine_coreml.hugging_face_model import SAMPLE_RATE, START_OF_TRANSCRIPT_TOKEN_ID
from moonshine_coreml.pytorch.models.baseline import (
    build_causal_attention_mask,
    build_cross_attention_mask,
    count_real_encoder_frames,
)
from moonshine_coreml.pytorch.models.v1 import DISALLOWED_SCORE
from moonshine_coreml.pytorch.models.v1_decoder import DECODER_FRAME_COUNT, MAX_RECORDING_SECONDS

ENCODER_CHANNEL_COUNT = 320
# The shortest possible, the four benchmark clips up to 15 s, either side of a chunk's 240 kept frames, and the limit.
REAL_FRAME_COUNTS = [1, 65, 184, 239, 240, 241, 290, 480, 749, 750]


def make_encoder_frames(frame_count: int) -> numpy.ndarray:
    random_number_generator = numpy.random.default_rng(seed=frame_count)
    return random_number_generator.standard_normal((frame_count, ENCODER_CHANNEL_COUNT)).astype(numpy.float32)


def frames_in_hugging_face_cross_attention(model, encoder_frames: numpy.ndarray) -> numpy.ndarray:
    """What layer 0's cross-attention makes its keys and values from, when HF's decoder gets encoder_frames."""
    received_frames = []

    def keep_received_frames(_module, _arguments, keyword_arguments):
        received_frames.append(keyword_arguments["key_value_states"].clone())

    hook = model.model.decoder.layers[0].encoder_attn.register_forward_pre_hook(keep_received_frames, with_kwargs=True)
    try:
        with torch.no_grad():
            model.model.decoder(
                input_ids=torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]]),
                attention_mask=build_causal_attention_mask(1),
                # HF adds the positions in place, so it gets a copy.
                encoder_hidden_states=torch.from_numpy(encoder_frames.copy())[None],
                encoder_attention_mask=build_cross_attention_mask(torch.ones(1, len(encoder_frames), dtype=torch.bool)),
                use_cache=False,
            )
    finally:
        hook.remove()
    (frames,) = received_frames
    return frames[0].numpy()


@pytest.mark.parametrize("real_frame_count", REAL_FRAME_COUNTS)
def test_prepared_inputs_are_hugging_faces(
    swift_programs, reference_model_and_tokenizer, real_frame_count, tmp_path
):
    model, _ = reference_model_and_tokenizer
    encoder_frames = make_encoder_frames(real_frame_count)
    expected_frames = frames_in_hugging_face_cross_attention(model, encoder_frames)
    # Otherwise the test would pass without the positions.
    assert (expected_frames != encoder_frames).any(axis=1).all()

    prepared = swift_programs.prepare_decoder(encoder_frames, tmp_path)
    assert numpy.array_equal(prepared.positioned_frames.view(numpy.uint32), expected_frames.view(numpy.uint32))
    expected_padded_frames = numpy.zeros((DECODER_FRAME_COUNT, ENCODER_CHANNEL_COUNT), dtype=numpy.float16)
    expected_padded_frames[:real_frame_count] = expected_frames.astype(numpy.float16)
    # As bits, so 0 and -0 count as different.
    assert numpy.array_equal(prepared.padded_frames.view(numpy.uint16), expected_padded_frames.view(numpy.uint16))
    padding_count = DECODER_FRAME_COUNT - real_frame_count
    expected_mask = numpy.array([0] * real_frame_count + [DISALLOWED_SCORE] * padding_count, dtype=numpy.float16)
    assert prepared.cross_attention_mask.tolist() == expected_mask.tolist()
    assert prepared.token_ids == [model.generation_config.decoder_start_token_id]


def test_frame_count_is_the_longest_recordings():
    assert count_real_encoder_frames(MAX_RECORDING_SECONDS * SAMPLE_RATE) == DECODER_FRAME_COUNT == 750


@pytest.mark.parametrize("value_count, message", [
    ((DECODER_FRAME_COUNT + 1) * ENCODER_CHANNEL_COUNT, "the clip has 751 encoder frames"),
    (0, "0 values isn't one or more frames"),
    (ENCODER_CHANNEL_COUNT + 1, "321 values isn't one or more frames"),
], ids=["over 15 s", "no frames", "part of a frame"])
def test_frames_that_do_not_fit_throw(swift_programs, value_count, message, tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as raised:
        swift_programs.prepare_decoder(numpy.zeros(value_count, dtype=numpy.float32), tmp_path)
    assert raised.value.returncode == 1
    assert message in raised.value.stderr


def test_a_position_table_of_another_size_throws(swift_programs, tmp_path):
    short_table = numpy.zeros((DECODER_FRAME_COUNT - 1, ENCODER_CHANNEL_COUNT), dtype="<f4")
    short_table.tofile(tmp_path / "audio_positions.f32")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        swift_programs.prepare_decoder(make_encoder_frames(1), tmp_path, tables_directory=tmp_path)
    assert "audio_positions.f32 has 958720 bytes" in raised.value.stderr


def test_missing_tables_throw(swift_programs, tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as raised:
        swift_programs.prepare_decoder(make_encoder_frames(1), tmp_path, tables_directory=tmp_path / "missing")
    assert "run scripts/models/export_decoder_tables.py" in raised.value.stderr

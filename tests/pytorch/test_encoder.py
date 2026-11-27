"""BaselineEncoder against HF's encoder, on its own.

HF gets each clip at its own length, with the sample mask that makes it apply window B. BaselineEncoder gets the
clip zero-padded to 35 s with the frame mask from prepare_encoder_inputs. So these tests also show that the fixed
length, the caller-made mask and the maskless embedder change no real frame.
"""

from dataclasses import dataclass

import pytest
import torch
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import sliding_window_mask_function

from moonshine_coreml.reference.hugging_face_model import SAMPLES_PER_FRAME, prepare_hugging_face_inputs
from moonshine_coreml.pytorch.encoder import (
    build_window_attention_mask,
    count_real_encoder_frames,
    prepare_encoder_inputs,
)

# float32 rounding gives differences around 1e-5. Counting the padded clip's frames as real gave 2.5.
MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE = 1e-3


@dataclass(frozen=True)
class EncoderOutputs:
    baseline_frames: torch.Tensor  # [1, 1750, 320]
    baseline_frame_mask: torch.Tensor  # int32 [1, 1750]
    hugging_face_frames: torch.Tensor  # [1, real frame count, 320]


@pytest.fixture(scope="module")
def encoder_outputs(reference_model_and_tokenizer, baseline_encoder, test_audio_samples) -> EncoderOutputs:
    model, _ = reference_model_and_tokenizer
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        baseline_frames = baseline_encoder(audio_input, encoder_frame_mask)
        hugging_face_frames = model.model.encoder(*prepare_hugging_face_inputs(test_audio_samples)).last_hidden_state
    return EncoderOutputs(baseline_frames, encoder_frame_mask, hugging_face_frames)


def test_real_frame_count_formula_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    sample_counts = torch.arange(1, 20 * SAMPLES_PER_FRAME)
    # HF's reference input is the clip rounded up to whole 5 ms frames, so that is what HF's formula gets.
    padded_sample_counts = -(-sample_counts // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME
    assert torch.equal(
        count_real_encoder_frames(sample_counts), model._get_feat_extract_output_lengths(padded_sample_counts)
    )


def test_window_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    encoder_config = model.model.encoder.config
    frame_count, real_frame_count = 40, 27
    real_frame_mask = torch.arange(frame_count)[None, :] < real_frame_count
    for sliding_window in encoder_config.sliding_windows:
        hugging_face_mask = create_bidirectional_mask(
            config=encoder_config,
            inputs_embeds=torch.zeros(1, frame_count, encoder_config.hidden_size),
            attention_mask=real_frame_mask,
            and_mask_function=sliding_window_mask_function(sliding_window),
        )
        assert torch.equal(build_window_attention_mask(real_frame_mask, sliding_window), hugging_face_mask)


def test_marks_as_many_real_frames_as_hugging_face_makes(encoder_outputs):
    assert int(encoder_outputs.baseline_frame_mask.sum()) == encoder_outputs.hugging_face_frames.shape[1]


def test_real_frames_match_hugging_face(encoder_outputs):
    real_frame_count = encoder_outputs.hugging_face_frames.shape[1]
    largest_difference = float(
        (encoder_outputs.baseline_frames[:, :real_frame_count] - encoder_outputs.hugging_face_frames).abs().max()
    )
    assert largest_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE


def test_padding_frames_are_finite(encoder_outputs):
    # The decoder masks padding frames out, but a NaN there would still leak through as NaN x 0 = NaN.
    assert torch.isfinite(encoder_outputs.baseline_frames).all()

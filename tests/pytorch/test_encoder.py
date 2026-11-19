"""Unit tests: NaiveEncoder against HF's encoder.

HF gets each clip at its own length; NaiveEncoder gets it padded to the fixed 35 s. So these tests also
show that the padding changes nothing.
"""

import torch

from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME, prepare_hugging_face_inputs
from moonshine_coreml.pytorch.encoder import count_real_encoder_frames, pad_to_fixed_length

# float32 rounding gives differences around 1e-5. The padding mistake this guards against gave 2.5.
MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE = 1e-3


def run_both_encoders(reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, audio_samples):
    model, _ = reference_model_and_tokenizer
    naive_encoder, _ = naive_pytorch_encoder_and_decoder
    with torch.no_grad():
        encoder_frames, encoder_frame_mask = naive_encoder(*pad_to_fixed_length(audio_samples))
        hugging_face_output = model.model.encoder(*prepare_hugging_face_inputs(audio_samples))
    return encoder_frames, encoder_frame_mask, hugging_face_output


def test_real_frame_count_formula_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    sample_counts = torch.arange(1, 20 * SAMPLES_PER_FRAME)
    # HF's reference input is the clip rounded up to whole 5 ms frames, so that is what HF's formula gets.
    padded_sample_counts = -(-sample_counts // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME
    assert torch.equal(count_real_encoder_frames(sample_counts), model._get_feat_extract_output_lengths(padded_sample_counts))


def test_marks_the_same_real_frames_as_hugging_face(
    reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
):
    _, encoder_frame_mask, hugging_face_output = run_both_encoders(
        reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
    )
    assert int(encoder_frame_mask.sum()) == hugging_face_output.last_hidden_state.shape[1]


def test_real_frames_match_hugging_face(
    reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
):
    encoder_frames, encoder_frame_mask, hugging_face_output = run_both_encoders(
        reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
    )
    real_frame_count = int(encoder_frame_mask.sum())
    largest_difference = float(
        (encoder_frames[:, :real_frame_count] - hugging_face_output.last_hidden_state[:, :real_frame_count]).abs().max()
    )
    assert largest_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE


def test_padding_frames_are_finite(
    reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
):
    # The decoder masks padding frames out, but a NaN there would still leak through as NaN x 0 = NaN.
    encoder_frames, _, _ = run_both_encoders(
        reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
    )
    assert torch.isfinite(encoder_frames).all()

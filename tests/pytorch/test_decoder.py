"""Unit tests: NaiveDecoder against the logits HF's generate() produced at each step, using its cache.

Both get the same tokens (the ones generate() chose) and the same encoder frames (from NaiveEncoder,
which test_encoder.py checks against HF).
"""

import torch

from moonshine_coreml.hugging_face_model import max_token_count_for_audio, prepare_hugging_face_inputs
from moonshine_coreml.pytorch.encoder import pad_to_fixed_length
from moonshine_coreml.pytorch.pipeline import START_OF_TRANSCRIPT_TOKEN_ID

# float32 rounding gives differences around 5e-5. Logits themselves range over tens.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


def test_logits_match_generate_at_every_step(
    reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, unit_test_audio_samples
):
    model, _ = reference_model_and_tokenizer
    naive_encoder, naive_decoder = naive_pytorch_encoder_and_decoder
    input_values, attention_mask = prepare_hugging_face_inputs(unit_test_audio_samples)
    with torch.no_grad():
        generation = model.generate(
            input_values,
            attention_mask=attention_mask,
            max_length=max_token_count_for_audio(len(unit_test_audio_samples)),
            output_logits=True,
            return_dict_in_generate=True,
        )
        encoder_frames, encoder_frame_mask = naive_encoder(*pad_to_fixed_length(unit_test_audio_samples))
        for step_index, hugging_face_logits in enumerate(generation.logits):
            naive_logits = naive_decoder(generation.sequences[:, : step_index + 1], encoder_frames, encoder_frame_mask)
            assert float((naive_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE, step_index
            assert int(naive_logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_does_not_modify_the_encoder_frames_it_is_given(
    naive_pytorch_encoder_and_decoder, unit_test_audio_samples
):
    # HF's decoder adds its position embedding to the encoder frames in place. The naive decoder is called
    # with the same frames on every step, so it must leave them untouched or the embedding piles up.
    naive_encoder, naive_decoder = naive_pytorch_encoder_and_decoder
    with torch.no_grad():
        encoder_frames, encoder_frame_mask = naive_encoder(*pad_to_fixed_length(unit_test_audio_samples))
        encoder_frames_before = encoder_frames.clone()
        token_ids = torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]])
        first_logits = naive_decoder(token_ids, encoder_frames, encoder_frame_mask)
        second_logits = naive_decoder(token_ids, encoder_frames, encoder_frame_mask)
    assert torch.equal(encoder_frames, encoder_frames_before)
    assert torch.equal(first_logits, second_logits)

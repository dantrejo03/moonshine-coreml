"""BaselineDecoder against HF, on its own.

The decoder gets HF's encoder output (padded to the fixed frame count, with its mask), not BaselineEncoder's,
so a failure here can only be the decoder's. Each step it gets the tokens HF's generate() chose so far, and its
scores are compared with the scores generate() produced at that step using its cache.
"""

import torch
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask

from moonshine_coreml.reference.hugging_face_model import END_OF_TRANSCRIPT_TOKEN_ID, START_OF_TRANSCRIPT_TOKEN_ID
from moonshine_coreml.pytorch.decoder import (
    MAX_DECODER_TOKEN_COUNT,
    build_causal_attention_mask,
    build_cross_attention_mask,
)
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT

# float32 rounding gives differences around 5e-5. Logits themselves range over tens.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


def test_token_ids_match_the_model_config(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    assert model.generation_config.decoder_start_token_id == START_OF_TRANSCRIPT_TOKEN_ID
    assert model.generation_config.eos_token_id == END_OF_TRANSCRIPT_TOKEN_ID


def test_causal_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    decoder_config = model.model.decoder.config
    for token_count in [1, 2, 7]:
        hugging_face_mask = create_causal_mask(
            config=decoder_config,
            inputs_embeds=torch.zeros(1, token_count, decoder_config.hidden_size),
            attention_mask=None,
            past_key_values=None,
            # By default HF skips the mask and uses SDPA's is_causal flag instead; this asks for the mask.
            allow_is_causal_skip=False,
        )
        assert torch.equal(build_causal_attention_mask(token_count), hugging_face_mask)


def test_cross_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    decoder_config = model.model.decoder.config
    token_count, frame_count, real_frame_count = 3, 40, 27
    real_frame_mask = torch.arange(frame_count)[None, :] < real_frame_count
    hugging_face_mask = create_bidirectional_mask(
        config=decoder_config,
        inputs_embeds=torch.zeros(1, token_count, decoder_config.hidden_size),
        attention_mask=real_frame_mask,
        encoder_hidden_states=torch.zeros(1, frame_count, decoder_config.hidden_size),
    )
    assert torch.equal(build_cross_attention_mask(real_frame_mask).expand_as(hugging_face_mask), hugging_face_mask)


def test_logits_match_generate_at_every_step(baseline_decoder, generate_reference):
    with torch.no_grad():
        for step_index, hugging_face_logits in enumerate(generate_reference.logits_per_step):
            baseline_logits = baseline_decoder(
                generate_reference.token_ids[:, : step_index + 1],
                generate_reference.encoder_frames,
                generate_reference.encoder_frame_mask,
            )
            assert float((baseline_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE, step_index
            assert int(baseline_logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_matches_hugging_face_at_the_longest_token_input(reference_model_and_tokenizer, baseline_decoder):
    # The token count is the one input that varies. Real clips stop well short of the cap, so this checks the
    # cap against HF's own decoder forward, which builds its own masks.
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    hidden_size = model.model.decoder.config.hidden_size
    token_ids = torch.randint(3, model.config.vocab_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        baseline_logits = baseline_decoder(token_ids.to(torch.int32), encoder_frames, encoder_frame_mask)
        hugging_face_output = model.model.decoder(
            input_ids=token_ids,
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=False,
        )
        hugging_face_logits = model.proj_out(hugging_face_output.last_hidden_state[:, -1])
    assert float((baseline_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE


def test_does_not_modify_the_encoder_frames_it_is_given(baseline_decoder, generate_reference):
    # HF's decoder adds its position embedding to the encoder frames in place. The baseline decoder is called
    # with the same frames on every step, so it must leave them untouched or the embedding piles up.
    encoder_frames = generate_reference.encoder_frames.clone()
    token_ids = torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]], dtype=torch.int32)
    with torch.no_grad():
        first_logits = baseline_decoder(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
        second_logits = baseline_decoder(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
    assert torch.equal(encoder_frames, generate_reference.encoder_frames)
    assert torch.equal(first_logits, second_logits)

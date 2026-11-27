"""CrossAttentionCacheBuilder and CrossAttentionCachedDecoder against HF, each on its own.

HF's reference cache comes from HF's own decoder, run with its cache on, on the padded encoder frames and the start
token: the cross-attention cache generate() fills on its first step and reads after, here covering all
ENCODER_FRAME_COUNT frames. The builder must reproduce it exactly.

The decoder gets HF's cache, not the builder's, so a failure there can only be the decoder's. As in test_decoder.py,
each step it gets the tokens HF's generate() chose so far, and its scores are compared with generate()'s at that step.
"""

import pytest
import torch
from transformers import MoonshineStreamingForConditionalGeneration

from moonshine_coreml.reference.hugging_face_model import START_OF_TRANSCRIPT_TOKEN_ID
from moonshine_coreml.pytorch.cross_attention_cache import PADDED_CROSS_ATTENTION_ROW_WIDTH
from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT

# Stage 2's bar: float32 rounding gives differences around 5e-5. Logits themselves range over tens.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


def run_hugging_face_cross_attention_cache(
    model: MoonshineStreamingForConditionalGeneration, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF's cross-attention keys and values for these frames, each [layer_count, head_count, frame_count, head_dim]."""
    with torch.no_grad():
        decoder_output = model.model.decoder(
            input_ids=torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]]),
            # HF adds its position embedding to these frames in place.
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=True,
        )
    cache_layers = decoder_output.past_key_values.cross_attention_cache.layers
    return torch.cat([layer.keys for layer in cache_layers]), torch.cat([layer.values for layer in cache_layers])


@pytest.fixture(scope="module")
def hugging_face_cross_attention_cache(reference_model_and_tokenizer, generate_reference):
    model, _ = reference_model_and_tokenizer
    return run_hugging_face_cross_attention_cache(
        model, generate_reference.encoder_frames, generate_reference.encoder_frame_mask
    )


def test_builder_matches_hugging_face_cache_exactly(
    cross_attention_cache_builder, hugging_face_cross_attention_cache, generate_reference
):
    # The same operations in the same order as HF, so the same numbers: any difference means the operations differ.
    with torch.no_grad():
        builder_keys, builder_values = cross_attention_cache_builder(generate_reference.encoder_frames)
    hugging_face_keys, hugging_face_values = hugging_face_cross_attention_cache
    for name, builder_tensor, hugging_face_tensor in [
        ("keys", builder_keys, hugging_face_keys),
        ("values", builder_values, hugging_face_values),
    ]:
        assert builder_tensor.shape == hugging_face_tensor.shape, name
        largest_difference = float((builder_tensor - hugging_face_tensor).abs().max())
        assert torch.equal(builder_tensor, hugging_face_tensor), f"{name}: max abs difference {largest_difference:.2e}"


def test_padded_builder_matches_the_builder_then_zeros(
    cross_attention_cache_builder, padded_cross_attention_cache_builder, generate_reference
):
    with torch.no_grad():
        cache = cross_attention_cache_builder(generate_reference.encoder_frames)
        padded_cache = padded_cross_attention_cache_builder(generate_reference.encoder_frames)
    for name, rows, padded_rows in zip(["keys", "values"], cache, padded_cache):
        head_dim = rows.shape[-1]
        assert padded_rows.shape == (*rows.shape[:-1], PADDED_CROSS_ATTENTION_ROW_WIDTH), name
        assert torch.equal(padded_rows[..., :head_dim], rows), name
        assert not padded_rows[..., head_dim:].any(), name


def test_decoder_logits_match_generate_at_every_step(
    cross_attention_cached_decoder, hugging_face_cross_attention_cache, generate_reference
):
    hugging_face_keys, hugging_face_values = hugging_face_cross_attention_cache
    with torch.no_grad():
        for step_index, hugging_face_logits in enumerate(generate_reference.logits_per_step):
            decoder_logits = cross_attention_cached_decoder(
                generate_reference.token_ids[:, : step_index + 1],
                hugging_face_keys,
                hugging_face_values,
                generate_reference.encoder_frame_mask,
            )
            largest_difference = float((decoder_logits - hugging_face_logits).abs().max())
            assert largest_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE, step_index
            assert int(decoder_logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_decoder_matches_hugging_face_at_the_longest_token_input(
    reference_model_and_tokenizer, cross_attention_cached_decoder
):
    # As in test_decoder.py: real clips stop well short of the token cap, so random tokens and frames check the cap
    # against HF's own decoder forward, which builds its own masks and projects the frames itself.
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    hidden_size = model.model.decoder.config.hidden_size
    token_ids = torch.randint(3, model.config.vocab_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    hugging_face_keys, hugging_face_values = run_hugging_face_cross_attention_cache(
        model, encoder_frames, encoder_frame_mask
    )
    with torch.no_grad():
        decoder_logits = cross_attention_cached_decoder(
            token_ids.to(torch.int32), hugging_face_keys, hugging_face_values, encoder_frame_mask
        )
        hugging_face_output = model.model.decoder(
            input_ids=token_ids,
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=False,
        )
        hugging_face_logits = model.proj_out(hugging_face_output.last_hidden_state[:, -1])
    assert float((decoder_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE


def test_builder_does_not_modify_the_encoder_frames_it_is_given(cross_attention_cache_builder, generate_reference):
    # HF's decoder adds its position embedding to the frames in place; the builder must not, or the caller's frames
    # change under it.
    encoder_frames = generate_reference.encoder_frames.clone()
    with torch.no_grad():
        cross_attention_cache_builder(encoder_frames)
    assert torch.equal(encoder_frames, generate_reference.encoder_frames)

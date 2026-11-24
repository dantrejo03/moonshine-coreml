"""SelfAttentionCachedDecoder against HF: one token per step, the caller filling the self-attention cache.

Each signal runs as the pipeline will: the start token then generate()'s picks, one per step, each step's keys and
values written into the cache for the next (run_self_attention_cached_decoder_steps). generate()
runs the same way, one token per step with this kind of cache, so both its scores at every step and the cache it ends
with are the reference. The cross-attention cache comes from CrossAttentionCacheBuilder, which stage 7 proved gives
HF's exactly, so a failure here can only be the self-attention step's.
"""

import pytest
import torch

from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT
from moonshine_coreml.pytorch.self_attention_cache import (
    SELF_ATTENTION_CACHE_SLOT_COUNT,
    run_self_attention_cached_decoder_steps,
)

# Stage 2's bar: float32 rounding gives differences around 5e-5. Logits themselves range over tens.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3
# The same bar for the keys and values the step returns. Layer 0's are computed exactly as HF does; later layers'
# depend on attention, where the masked empty slots change the order of float32 sums slightly.
MAX_ALLOWED_KEY_VALUE_DIFFERENCE = 1e-3


@pytest.fixture(scope="module")
def steps_on_generate_tokens(cross_attention_cache_builder, self_attention_cached_decoder, generate_reference):
    """Every step generate() took: the tokens it had fed by then, minus the last token, which it never fed back."""
    with torch.no_grad():
        cross_attention_keys, cross_attention_values = cross_attention_cache_builder(generate_reference.encoder_frames)
    step_count = len(generate_reference.logits_per_step)
    return list(run_self_attention_cached_decoder_steps(
        self_attention_cached_decoder,
        generate_reference.token_ids[:, :step_count],
        cross_attention_keys,
        cross_attention_values,
        generate_reference.encoder_frame_mask,
    ))


def test_logits_match_generate_at_every_step(steps_on_generate_tokens, generate_reference):
    for step_index, (step, hugging_face_logits) in enumerate(
        zip(steps_on_generate_tokens, generate_reference.logits_per_step, strict=True)
    ):
        largest_difference = float((step.logits - hugging_face_logits).abs().max())
        assert largest_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE, (step_index, largest_difference)
        assert int(step.logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_returned_keys_and_values_match_generate_cache(steps_on_generate_tokens, generate_reference):
    # generate()'s cache slot i holds what its step i stored; ours is what step i returned for the caller to store.
    returned_keys = torch.cat([step.new_self_attention_keys for step in steps_on_generate_tokens], dim=2)
    returned_values = torch.cat([step.new_self_attention_values for step in steps_on_generate_tokens], dim=2)
    for name, returned, hugging_face in [
        ("keys", returned_keys, generate_reference.self_attention_keys),
        ("values", returned_values, generate_reference.self_attention_values),
    ]:
        assert returned.shape == hugging_face.shape, name
        largest_difference = float((returned - hugging_face).abs().max())
        assert largest_difference <= MAX_ALLOWED_KEY_VALUE_DIFFERENCE, (name, largest_difference)


def test_matches_hugging_face_at_every_position_up_to_the_cap(
    reference_model_and_tokenizer, cross_attention_cache_builder, self_attention_cached_decoder
):
    # Real clips stop well short of the cap, so random tokens and frames fill every slot, as in stages 2 and 7. HF's
    # decoder runs once on all of them without a cache, building its own masks and rotary angles; its output at
    # position p is what our step p must score.
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    hidden_size = model.model.decoder.config.hidden_size
    token_ids = torch.randint(
        3, model.config.vocab_size, (1, SELF_ATTENTION_CACHE_SLOT_COUNT), generator=generator, dtype=torch.int32
    )
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        hugging_face_output = model.model.decoder(
            input_ids=token_ids,
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=False,
        )
        hugging_face_logits_per_position = model.proj_out(hugging_face_output.last_hidden_state[0])
        cross_attention_keys, cross_attention_values = cross_attention_cache_builder(encoder_frames)
    steps = run_self_attention_cached_decoder_steps(
        self_attention_cached_decoder, token_ids, cross_attention_keys, cross_attention_values, encoder_frame_mask
    )
    for position, (step, hugging_face_logits) in enumerate(zip(steps, hugging_face_logits_per_position, strict=True)):
        largest_difference = float((step.logits[0] - hugging_face_logits).abs().max())
        assert largest_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE, (position, largest_difference)


def test_never_reads_the_padding_of_the_cross_attention_rows(
    cross_attention_cache_builder, padded_cross_attention_cache_builder, self_attention_cached_decoder,
    generate_reference, steps_on_generate_tokens,
):
    # NaN in the padding: any use of it, even times 0, would make the scores NaN.
    with torch.no_grad():
        padded_cache = padded_cross_attention_cache_builder(generate_reference.encoder_frames)
        head_dim = cross_attention_cache_builder(generate_reference.encoder_frames)[0].shape[-1]
    for padded_rows in padded_cache:
        padded_rows[..., head_dim:] = torch.nan
    steps = run_self_attention_cached_decoder_steps(
        self_attention_cached_decoder,
        generate_reference.token_ids[:, : len(steps_on_generate_tokens)],
        *padded_cache,
        generate_reference.encoder_frame_mask,
    )
    for step_index, (padded_step, step) in enumerate(zip(steps, steps_on_generate_tokens, strict=True)):
        assert torch.equal(padded_step.logits, step.logits), step_index
        assert torch.equal(padded_step.new_self_attention_keys, step.new_self_attention_keys), step_index
        assert torch.equal(padded_step.new_self_attention_values, step.new_self_attention_values), step_index

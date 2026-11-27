"""V1's own decoder in PyTorch against HF's generate(), with the cross-attention cache on and off.

The decoder gets generate()'s tokens one per step, as the caller feeds them. generate() runs the same way, with a cache
of its own, so its scores at every step and the cache it ends with are the reference. Signals are the ones up to 15 s.

    .venv/bin/python -m pytest tests/pytorch/models/test_v1_decoder.py
"""

import pytest
import torch
from torch.nn import functional

from moonshine_coreml.versions.baseline.pytorch import build_causal_attention_mask, build_cross_attention_mask
from moonshine_coreml.pytorch.models.v1.v1 import ExplicitCacheDecoder, StatefulDecoder
from moonshine_coreml.pytorch.models.v1.v1_support import (
    CROSS_ATTENTION_CACHE_SHAPE,
    DECODER_FRAME_COUNT,
    DECODER_STEP_COUNT,
    HEAD_DIM,
    make_cross_attention_input,
    make_rotary_tables,
    make_self_attention_mask,
    make_step_inputs,
    prepare_decoder_inputs,
    run_decoder_steps,
)

# Stage 2's bars, on logits that range over tens, and stage 9's on the cache.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3
MAX_ALLOWED_KEY_VALUE_DIFFERENCE = 1e-3
CACHE_SETTINGS = pytest.mark.parametrize("uses_cross_attention_cache", [False, True], ids=["cache off", "cache on"])


@pytest.fixture(scope="module")
def model(reference_model_and_tokenizer):
    return reference_model_and_tokenizer[0]


@pytest.fixture(scope="module")
def rotary_tables(model):
    return make_rotary_tables(model)


def prepare(model, encoder_frames, uses_cross_attention_cache):
    """The cross-attention mask and input, from the clip's frames without padding."""
    prepared = prepare_decoder_inputs(model, encoder_frames)
    return prepared.cross_attention_mask, make_cross_attention_input(model, prepared, uses_cross_attention_cache)


def real_frames(generate_reference) -> torch.Tensor:
    return generate_reference.encoder_frames[:, : int(generate_reference.encoder_frame_mask.sum())]


def steps_fed_to(generate_reference) -> list[int]:
    """generate()'s tokens, without the last, which it never fed back."""
    return generate_reference.token_ids[0, : len(generate_reference.logits_per_step)].tolist()


@CACHE_SETTINGS
def test_logits_and_cache_match_generate_at_every_step(
    model, rotary_tables, generate_reference_up_to_15_seconds, uses_cross_attention_cache
):
    reference = generate_reference_up_to_15_seconds
    decoder = StatefulDecoder(model, uses_cross_attention_cache).eval()
    token_ids = steps_fed_to(reference)
    logits_per_step = run_decoder_steps(
        decoder, token_ids, rotary_tables, *prepare(model, real_frames(reference), uses_cross_attention_cache)
    )
    for step, (logits, hugging_face_logits) in enumerate(zip(logits_per_step, reference.logits_per_step, strict=True)):
        largest_difference = float((logits - hugging_face_logits).abs().max())
        assert largest_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE, (step, largest_difference)
        assert int(logits.argmax()) == int(hugging_face_logits.argmax()), step

    step_count = len(token_ids)
    for name, state, hugging_face_cache in [
        ("keys", decoder.self_attention_keys, reference.self_attention_keys),
        ("values", decoder.self_attention_values, reference.self_attention_values),
    ]:
        largest_difference = float((state[:, :, :step_count, :HEAD_DIM] - hugging_face_cache).abs().max())
        assert largest_difference <= MAX_ALLOWED_KEY_VALUE_DIFFERENCE, (name, largest_difference)
        assert (state[:, :, step_count:] == 0).all(), f"{name}: a row after the last step was written"
        assert (state[..., HEAD_DIM:] == 0).all(), f"{name}: the padding was written"


def make_random_clip(model, frame_count: int, seed: int) -> tuple[list[int], torch.Tensor]:
    """Enough tokens for every step, and frames."""
    generator = torch.Generator().manual_seed(seed)
    token_ids = torch.randint(3, model.config.vocab_size, (DECODER_STEP_COUNT,), generator=generator).tolist()
    return token_ids, torch.randn(1, frame_count, model.model.decoder.config.hidden_size, generator=generator)


def hugging_face_logits_per_position(model, token_ids: list[int], encoder_frames: torch.Tensor) -> torch.Tensor:
    """HF's decoder on all the tokens at once, without a cache. Its output at position p is what step p must score."""
    real_frame_mask = torch.ones(1, encoder_frames.shape[1], dtype=torch.bool)
    with torch.no_grad():
        output = model.model.decoder(
            input_ids=torch.tensor([token_ids]),
            attention_mask=build_causal_attention_mask(len(token_ids)),
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=build_cross_attention_mask(real_frame_mask),
            use_cache=False,
        )
        return model.proj_out(output.last_hidden_state[0])


@CACHE_SETTINGS
@pytest.mark.parametrize("frame_count", [1, 250, DECODER_FRAME_COUNT])
def test_matches_hugging_face_at_every_position(model, rotary_tables, frame_count, uses_cross_attention_cache):
    # Real clips stop short of the cap, so random tokens fill every row.
    token_ids, encoder_frames = make_random_clip(model, frame_count, seed=0)
    logits_per_step = run_decoder_steps(
        StatefulDecoder(model, uses_cross_attention_cache).eval(),
        token_ids,
        rotary_tables,
        *prepare(model, encoder_frames, uses_cross_attention_cache),
    )
    reference_logits = hugging_face_logits_per_position(model, token_ids, encoder_frames)
    for position, (logits, expected_logits) in enumerate(zip(logits_per_step, reference_logits, strict=True)):
        largest_difference = float((logits[0] - expected_logits).abs().max())
        assert largest_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE, (position, largest_difference)


def test_the_cache_changes_no_logit(model, rotary_tables):
    token_ids, encoder_frames = make_random_clip(model, frame_count=250, seed=1)
    off, on = (
        torch.cat(list(run_decoder_steps(
            StatefulDecoder(model, uses_cross_attention_cache).eval(),
            token_ids,
            rotary_tables,
            *prepare(model, encoder_frames, uses_cross_attention_cache),
        )))
        for uses_cross_attention_cache in (False, True)
    )
    assert torch.equal(off, on)


@CACHE_SETTINGS
def test_an_earlier_clips_state_changes_nothing(model, rotary_tables, uses_cross_attention_cache):
    """The longest transcript first, then a short one on the same decoder: the rows it leaves behind are hidden."""
    used_decoder = StatefulDecoder(model, uses_cross_attention_cache).eval()
    earlier_token_ids, earlier_frames = make_random_clip(model, DECODER_FRAME_COUNT, seed=2)
    earlier_inputs = prepare(model, earlier_frames, uses_cross_attention_cache)
    list(run_decoder_steps(used_decoder, earlier_token_ids, rotary_tables, *earlier_inputs))

    token_ids, encoder_frames = make_random_clip(model, frame_count=65, seed=3)
    inputs = prepare(model, encoder_frames, uses_cross_attention_cache)
    new_decoder = StatefulDecoder(model, uses_cross_attention_cache).eval()
    on_used, on_new = (
        torch.cat(list(run_decoder_steps(decoder, token_ids[:20], rotary_tables, *inputs)))
        for decoder in (used_decoder, new_decoder)
    )
    assert (on_used - on_new).abs().max() <= MAX_ALLOWED_LOGIT_DIFFERENCE


def test_never_reads_the_padding_of_the_cross_attention_rows(model, rotary_tables):
    # NaN in the padding: any use of it, even times 0, would make the scores NaN.
    token_ids, encoder_frames = make_random_clip(model, frame_count=250, seed=4)
    cross_attention_mask, keys_and_values = prepare(model, encoder_frames, uses_cross_attention_cache=True)
    assert all(rows.shape == CROSS_ATTENTION_CACHE_SHAPE for rows in keys_and_values)
    padded_with_nan = tuple(
        functional.pad(rows[..., :HEAD_DIM], (0, rows.shape[-1] - HEAD_DIM), value=torch.nan) for rows in keys_and_values
    )
    with_zeros, with_nan = (
        torch.cat(list(run_decoder_steps(
            StatefulDecoder(model, True).eval(), token_ids, rotary_tables, cross_attention_mask, rows
        )))
        for rows in (keys_and_values, padded_with_nan)
    )
    assert torch.equal(with_zeros, with_nan)


@CACHE_SETTINGS
def test_explicit_cache_decoder_is_the_same_decoder(model, rotary_tables, uses_cross_attention_cache):
    token_ids, encoder_frames = make_random_clip(model, frame_count=250, seed=5)
    cross_attention_mask, cross_attention_input = prepare(model, encoder_frames, uses_cross_attention_cache)
    stateful_decoder = StatefulDecoder(model, uses_cross_attention_cache).eval()
    explicit_decoder = ExplicitCacheDecoder(model, uses_cross_attention_cache).eval()
    keys = torch.zeros_like(stateful_decoder.self_attention_keys)
    values = torch.zeros_like(stateful_decoder.self_attention_values)
    stateful_logits = run_decoder_steps(
        stateful_decoder, token_ids, rotary_tables, cross_attention_mask, cross_attention_input
    )
    for position, logits in enumerate(stateful_logits):
        with torch.no_grad():
            explicit_logits, keys, values = explicit_decoder(
                *make_step_inputs(token_ids[position], position, rotary_tables),
                cross_attention_mask,
                keys,
                values,
                *cross_attention_input,
            )
        assert torch.equal(explicit_logits, logits), position
    assert torch.equal(keys, stateful_decoder.self_attention_keys)
    assert torch.equal(values, stateful_decoder.self_attention_values)


def test_masks_hide_exactly_what_they_should():
    assert (make_self_attention_mask(0) == 0).sum() == 1
    assert (make_self_attention_mask(DECODER_STEP_COUNT - 1) == 0).all()


@pytest.mark.parametrize("frame_count", [0, DECODER_FRAME_COUNT + 1])
def test_frames_that_do_not_fit_raise(model, frame_count):
    with pytest.raises(ValueError, match=f"{frame_count} encoder frames"):
        prepare_decoder_inputs(model, torch.zeros(1, frame_count, 320))

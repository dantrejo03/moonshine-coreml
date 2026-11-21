"""Each Core ML decoder package against the PyTorch module it was converted from: the baseline decoder against
BaselineDecoder, and the cross-attention cached decoder against CrossAttentionCachedDecoder.

Both get identical inputs: HF's encoder output (padded to the fixed frame count, with its mask), not either encoder
package's, so a failure here can only be the decoder's. The cached decoder gets the cache CrossAttentionCacheBuilder
makes from those frames, not a builder package's. Each step they get the tokens HF's generate() chose so far. Stages 2
and 7 proved both PyTorch modules match HF, so any difference here comes from conversion or precision.

    .venv/bin/python -m pytest tests/coreml/test_decoder.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.comparison import cosine_per_row
from moonshine_coreml.coreml.prediction import (
    COMPUTE_UNITS_BY_PRECISION,
    predict_logits,
    predict_logits_from_cross_attention_cache,
)
from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)

# float32 checks the conversion, so it gets stage 2's bar: float32 rounding gives differences around 5e-5, while the
# logits themselves range over tens.
FLOAT32_MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3
# float16 measures precision loss. A starting bar, from ~/moonshine-coreml-conversion, applied to every single step.
FLOAT16_MIN_ALLOWED_STEP_COSINE = 0.999


@dataclass(frozen=True)
class DecoderComparison:
    """One signal's steps through a PyTorch decoder and through each Core ML decoder converted from it, on identical
    inputs."""

    pytorch_logits_per_step: numpy.ndarray  # float32 [step count, vocabulary]
    coreml_logits_per_step_by_precision: dict[str, numpy.ndarray]  # each float32 [step count, vocabulary]


@pytest.fixture(scope="module")
def baseline_decoder_comparison(
    baseline_decoder, coreml_decoders_by_precision, generate_reference
) -> DecoderComparison:
    encoder_frames = generate_reference.encoder_frames
    encoder_frame_mask = generate_reference.encoder_frame_mask
    pytorch_logits_per_step = []
    coreml_logits_per_step_by_precision = {precision_name: [] for precision_name in coreml_decoders_by_precision}
    for step_index in range(len(generate_reference.logits_per_step)):
        token_ids = generate_reference.token_ids[:, : step_index + 1]
        with torch.no_grad():
            pytorch_logits_per_step.append(baseline_decoder(token_ids, encoder_frames, encoder_frame_mask)[0].numpy())
        for precision_name, coreml_decoder in coreml_decoders_by_precision.items():
            coreml_logits = predict_logits(
                coreml_decoder, token_ids.numpy(), encoder_frames.numpy(), encoder_frame_mask.numpy()
            )
            coreml_logits_per_step_by_precision[precision_name].append(coreml_logits[0])
    return DecoderComparison(
        numpy.stack(pytorch_logits_per_step),
        {name: numpy.stack(logits) for name, logits in coreml_logits_per_step_by_precision.items()},
    )


@pytest.fixture(scope="module")
def cross_attention_cached_decoder_comparison(
    cross_attention_cache_builder,
    cross_attention_cached_decoder,
    coreml_cross_attention_cached_decoders_by_precision,
    generate_reference,
) -> DecoderComparison:
    encoder_frame_mask = generate_reference.encoder_frame_mask
    with torch.no_grad():
        cross_attention_keys, cross_attention_values = cross_attention_cache_builder(generate_reference.encoder_frames)
    pytorch_logits_per_step = []
    coreml_logits_per_step_by_precision = {
        precision_name: [] for precision_name in coreml_cross_attention_cached_decoders_by_precision
    }
    for step_index in range(len(generate_reference.logits_per_step)):
        token_ids = generate_reference.token_ids[:, : step_index + 1]
        with torch.no_grad():
            pytorch_logits = cross_attention_cached_decoder(
                token_ids, cross_attention_keys, cross_attention_values, encoder_frame_mask
            )
        pytorch_logits_per_step.append(pytorch_logits[0].numpy())
        for precision_name, coreml_decoder in coreml_cross_attention_cached_decoders_by_precision.items():
            coreml_logits = predict_logits_from_cross_attention_cache(
                coreml_decoder,
                token_ids.numpy(),
                cross_attention_keys.numpy(),
                cross_attention_values.numpy(),
                encoder_frame_mask.numpy(),
            )
            coreml_logits_per_step_by_precision[precision_name].append(coreml_logits[0])
    return DecoderComparison(
        numpy.stack(pytorch_logits_per_step),
        {name: numpy.stack(logits) for name, logits in coreml_logits_per_step_by_precision.items()},
    )


def describe_and_check_logits(
    label: str, precision_name: str, coreml_logits: numpy.ndarray, pytorch_logits: numpy.ndarray
) -> None:
    """Prints the numbers for logits [step count, vocabulary], then asserts the precision's bar and that every step's
    highest-scoring token is the same: that token is what greedy decoding feeds back next."""
    largest_difference = float(numpy.abs(coreml_logits - pytorch_logits).max())
    step_cosines = cosine_per_row(coreml_logits, pytorch_logits)
    worst_step = int(numpy.argmin(step_cosines))  # the first NaN, if there is one
    print(
        f"\n  {label}: {len(pytorch_logits)} steps, max abs {largest_difference:.2e}, "
        f"worst step cosine {step_cosines[worst_step]:.6f} at step {worst_step}"
    )

    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_LOGIT_DIFFERENCE
    else:
        assert step_cosines[worst_step] >= FLOAT16_MIN_ALLOWED_STEP_COSINE

    coreml_picks, pytorch_picks = coreml_logits.argmax(axis=-1), pytorch_logits.argmax(axis=-1)
    differing_steps = numpy.flatnonzero(coreml_picks != pytorch_picks)
    if differing_steps.size:
        step = int(differing_steps[0])
        coreml_pick, pytorch_pick = int(coreml_picks[step]), int(pytorch_picks[step])
        pytorch_gap = pytorch_logits[step, pytorch_pick] - pytorch_logits[step, coreml_pick]
        pytest.fail(
            f"{differing_steps.size} steps pick a different token, the first at step {step}: Core ML {coreml_pick}, "
            f"PyTorch {pytorch_pick}, which PyTorch scored {pytorch_gap:.3f} higher"
        )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_logits_match_baseline_decoder_at_every_step(baseline_decoder_comparison, precision_name, request):
    describe_and_check_logits(
        request.node.callspec.id,
        precision_name,
        baseline_decoder_comparison.coreml_logits_per_step_by_precision[precision_name],
        baseline_decoder_comparison.pytorch_logits_per_step,
    )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_logits_match_cross_attention_cached_decoder_at_every_step(
    cross_attention_cached_decoder_comparison, precision_name, request
):
    describe_and_check_logits(
        request.node.callspec.id,
        precision_name,
        cross_attention_cached_decoder_comparison.coreml_logits_per_step_by_precision[precision_name],
        cross_attention_cached_decoder_comparison.pytorch_logits_per_step,
    )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_matches_baseline_decoder_at_the_longest_token_input(
    baseline_decoder, coreml_decoders_by_precision, precision_name
):
    # The decoder was traced with 4 tokens and converted to take 1 to MAX_DECODER_TOKEN_COUNT. Real clips stop well
    # short of the cap, so random tokens and frames check the top of that range, as stage 2 did.
    generator = torch.Generator().manual_seed(0)
    hidden_size = baseline_decoder.decoder.config.encoder_config.hidden_size
    vocabulary_size = baseline_decoder.proj_out.out_features
    token_ids = torch.randint(3, vocabulary_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator, dtype=torch.int32)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        baseline_logits = baseline_decoder(token_ids, encoder_frames, encoder_frame_mask).numpy()
    coreml_logits = predict_logits(
        coreml_decoders_by_precision[precision_name],
        token_ids.numpy(),
        encoder_frames.numpy(),
        encoder_frame_mask.numpy(),
    )
    describe_and_check_logits(
        f"{precision_name}-{MAX_DECODER_TOKEN_COUNT} random tokens", precision_name, coreml_logits, baseline_logits
    )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_matches_cross_attention_cached_decoder_at_the_longest_token_input(
    cross_attention_cache_builder,
    cross_attention_cached_decoder,
    coreml_cross_attention_cached_decoders_by_precision,
    precision_name,
):
    # Converted the same way as the baseline decoder: traced with 4 tokens, flexible from 1 to MAX_DECODER_TOKEN_COUNT.
    generator = torch.Generator().manual_seed(0)
    hidden_size = cross_attention_cached_decoder.decoder.config.hidden_size
    vocabulary_size = cross_attention_cached_decoder.proj_out.out_features
    token_ids = torch.randint(3, vocabulary_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator, dtype=torch.int32)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        cross_attention_keys, cross_attention_values = cross_attention_cache_builder(encoder_frames)
        pytorch_logits = cross_attention_cached_decoder(
            token_ids, cross_attention_keys, cross_attention_values, encoder_frame_mask
        ).numpy()
    coreml_logits = predict_logits_from_cross_attention_cache(
        coreml_cross_attention_cached_decoders_by_precision[precision_name],
        token_ids.numpy(),
        cross_attention_keys.numpy(),
        cross_attention_values.numpy(),
        encoder_frame_mask.numpy(),
    )
    describe_and_check_logits(
        f"{precision_name}-{MAX_DECODER_TOKEN_COUNT} random tokens", precision_name, coreml_logits, pytorch_logits
    )

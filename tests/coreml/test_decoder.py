"""Each Core ML decoder package against the PyTorch module it was converted from: the baseline decoder against
BaselineDecoder, the cross-attention cached decoder against CrossAttentionCachedDecoder, and the self-attention cached
decoder against SelfAttentionCachedDecoder. That last one has two packages, for cross-attention cache rows of 40 and for
rows padded to 64.

Both get identical inputs: HF's encoder output (padded to the fixed frame count, with its mask), not either encoder
package's, so a failure here can only be the decoder's. The cached decoder gets the cache CrossAttentionCacheBuilder
makes from those frames, not a builder package's. Each step they get the tokens HF's generate() chose so far. The
self-attention cached decoder gets one of those tokens per step, and the self-attention cache the PyTorch module filled
from its own outputs, so each step's difference is that step's alone. Stages 2, 7 and 9 proved the PyTorch modules match
HF, so any difference here comes from conversion or precision.

    .venv/bin/python -m pytest tests/coreml/test_decoder.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.coreml.prediction import predict_logits_from_cross_attention_cache, predict_one_token_step
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT
from moonshine_coreml.versions.baseline.coreml import predict_logits
from moonshine_coreml.pytorch.self_attention_cache import (
    SELF_ATTENTION_CACHE_SLOT_COUNT,
    run_self_attention_cached_decoder_steps,
)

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


@dataclass(frozen=True)
class OneTokenStepComparison:
    """One signal's steps through SelfAttentionCachedDecoder and through each Core ML package converted from it, on
    identical inputs. Keys and values are each step's new ones, flattened: [step count, layers x heads x head_dim]."""

    logits: DecoderComparison
    keys: DecoderComparison
    values: DecoderComparison


def compare_one_token_steps(
    self_attention_cached_decoder,
    coreml_decoders_by_precision,
    token_ids: torch.Tensor,
    cross_attention_keys: torch.Tensor,
    cross_attention_values: torch.Tensor,
    encoder_frame_mask: torch.Tensor,
) -> OneTokenStepComparison:
    pytorch_outputs_per_step = {"logits": [], "keys": [], "values": []}
    coreml_outputs_per_step = {
        output_name: {precision_name: [] for precision_name in coreml_decoders_by_precision}
        for output_name in pytorch_outputs_per_step
    }
    for step in run_self_attention_cached_decoder_steps(
        self_attention_cached_decoder, token_ids, cross_attention_keys, cross_attention_values, encoder_frame_mask
    ):
        for output_name, output in zip(
            pytorch_outputs_per_step, [step.logits, step.new_self_attention_keys, step.new_self_attention_values]
        ):
            pytorch_outputs_per_step[output_name].append(output.numpy().reshape(-1))
        step_inputs = [step_input.numpy() for step_input in step.inputs]
        for precision_name, coreml_decoder in coreml_decoders_by_precision.items():
            for output_name, output in zip(pytorch_outputs_per_step, predict_one_token_step(coreml_decoder, *step_inputs)):
                coreml_outputs_per_step[output_name][precision_name].append(output.astype(numpy.float32).reshape(-1))
    return OneTokenStepComparison(**{
        output_name: DecoderComparison(
            numpy.stack(pytorch_outputs_per_step[output_name]),
            {name: numpy.stack(outputs) for name, outputs in coreml_outputs_per_step[output_name].items()},
        )
        for output_name in pytorch_outputs_per_step
    })


def describe_and_check_keys_and_values(label: str, precision_name: str, comparison: OneTokenStepComparison) -> None:
    """The keys and values each step returns for the cache, held to the logits' bars: float32 max abs, float16 cosine
    on every step. An error here doesn't show in this step's scores, only in later steps that read the cache."""
    for output_name, output_comparison in [("keys", comparison.keys), ("values", comparison.values)]:
        coreml_outputs = output_comparison.coreml_logits_per_step_by_precision[precision_name]
        pytorch_outputs = output_comparison.pytorch_logits_per_step
        largest_difference = float(numpy.abs(coreml_outputs - pytorch_outputs).max())
        step_cosines = cosine_per_row(coreml_outputs, pytorch_outputs)
        worst_step = int(numpy.argmin(step_cosines))
        print(
            f"\n  {label} new {output_name}: max abs {largest_difference:.2e}, "
            f"worst step cosine {step_cosines[worst_step]:.6f} at step {worst_step}"
        )
        if precision_name == "float32":
            assert largest_difference <= FLOAT32_MAX_ALLOWED_LOGIT_DIFFERENCE, output_name
        else:
            assert step_cosines[worst_step] >= FLOAT16_MIN_ALLOWED_STEP_COSINE, output_name


# The cross-attention cache's rows: 40 numbers wide, or padded to 64.
ROW_KINDS = ["unpadded", "padded"]


@pytest.fixture(scope="session")
def builder_and_coreml_decoders_by_row_kind(
    cross_attention_cache_builder,
    padded_cross_attention_cache_builder,
    coreml_self_attention_cached_decoders_by_precision,
    coreml_padded_cross_attention_decoders_by_precision,
) -> dict:
    return {
        "unpadded": (cross_attention_cache_builder, coreml_self_attention_cached_decoders_by_precision),
        "padded": (padded_cross_attention_cache_builder, coreml_padded_cross_attention_decoders_by_precision),
    }


@pytest.fixture(scope="module")
def one_token_step_comparison_by_row_kind(
    builder_and_coreml_decoders_by_row_kind, self_attention_cached_decoder, generate_reference
) -> dict[str, OneTokenStepComparison]:
    step_count = len(generate_reference.logits_per_step)
    comparison_by_row_kind = {}
    for row_kind, (cache_builder, coreml_decoders_by_precision) in builder_and_coreml_decoders_by_row_kind.items():
        with torch.no_grad():
            cross_attention_keys, cross_attention_values = cache_builder(generate_reference.encoder_frames)
        comparison_by_row_kind[row_kind] = compare_one_token_steps(
            self_attention_cached_decoder,
            coreml_decoders_by_precision,
            generate_reference.token_ids[:, :step_count],
            cross_attention_keys,
            cross_attention_values,
            generate_reference.encoder_frame_mask,
        )
    return comparison_by_row_kind


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
@pytest.mark.parametrize("row_kind", ROW_KINDS)
def test_one_token_steps_match_self_attention_cached_decoder(
    one_token_step_comparison_by_row_kind, row_kind, precision_name, request
):
    label = request.node.callspec.id
    comparison = one_token_step_comparison_by_row_kind[row_kind]
    describe_and_check_keys_and_values(label, precision_name, comparison)
    describe_and_check_logits(
        label,
        precision_name,
        comparison.logits.coreml_logits_per_step_by_precision[precision_name],
        comparison.logits.pytorch_logits_per_step,
    )


@pytest.fixture(scope="module")
def one_token_step_comparison_up_to_the_cap_by_row_kind(
    builder_and_coreml_decoders_by_row_kind, self_attention_cached_decoder
) -> dict[str, OneTokenStepComparison]:
    # Real clips stop well short of the cap, so random tokens and frames fill every slot, as in the other cap tests.
    generator = torch.Generator().manual_seed(0)
    hidden_size = self_attention_cached_decoder.decoder.config.hidden_size
    vocabulary_size = self_attention_cached_decoder.proj_out.out_features
    token_ids = torch.randint(
        3, vocabulary_size, (1, SELF_ATTENTION_CACHE_SLOT_COUNT), generator=generator, dtype=torch.int32
    )
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    comparison_by_row_kind = {}
    for row_kind, (cache_builder, coreml_decoders_by_precision) in builder_and_coreml_decoders_by_row_kind.items():
        with torch.no_grad():
            cross_attention_keys, cross_attention_values = cache_builder(encoder_frames)
        comparison_by_row_kind[row_kind] = compare_one_token_steps(
            self_attention_cached_decoder,
            coreml_decoders_by_precision,
            token_ids,
            cross_attention_keys,
            cross_attention_values,
            encoder_frame_mask,
        )
    return comparison_by_row_kind


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
@pytest.mark.parametrize("row_kind", ROW_KINDS)
def test_one_token_steps_match_self_attention_cached_decoder_up_to_the_cap(
    one_token_step_comparison_up_to_the_cap_by_row_kind, row_kind, precision_name
):
    label = f"{row_kind}-{precision_name}-{SELF_ATTENTION_CACHE_SLOT_COUNT} random tokens"
    comparison = one_token_step_comparison_up_to_the_cap_by_row_kind[row_kind]
    describe_and_check_keys_and_values(label, precision_name, comparison)
    describe_and_check_logits(
        label,
        precision_name,
        comparison.logits.coreml_logits_per_step_by_precision[precision_name],
        comparison.logits.pytorch_logits_per_step,
    )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_never_reads_the_padding_of_the_cross_attention_rows(
    padded_cross_attention_cache_builder,
    self_attention_cached_decoder,
    coreml_padded_cross_attention_decoders_by_precision,
    generate_reference,
    precision_name,
):
    # The first step's inputs, with ordinary random numbers where the builder puts zeros.
    with torch.no_grad():
        cross_attention_cache = padded_cross_attention_cache_builder(generate_reference.encoder_frames)
    first_step = next(run_self_attention_cached_decoder_steps(
        self_attention_cached_decoder,
        generate_reference.token_ids[:, :1],
        *cross_attention_cache,
        generate_reference.encoder_frame_mask,
    ))
    inputs = [step_input.numpy() for step_input in first_step.inputs]
    head_dim = self_attention_cached_decoder.decoder.layers[0].encoder_attn.head_dim
    generator = numpy.random.default_rng(seed=0)
    inputs_with_noise = list(inputs)
    for input_index in (5, 6):  # cross_attention_keys and cross_attention_values
        padded_rows = inputs[input_index].copy()
        padding = padded_rows[..., head_dim:]
        padding[...] = generator.standard_normal(padding.shape)
        inputs_with_noise[input_index] = padded_rows
    coreml_decoder = coreml_padded_cross_attention_decoders_by_precision[precision_name]
    for output, output_with_noise in zip(
        predict_one_token_step(coreml_decoder, *inputs), predict_one_token_step(coreml_decoder, *inputs_with_noise)
    ):
        assert numpy.array_equal(output, output_with_noise)

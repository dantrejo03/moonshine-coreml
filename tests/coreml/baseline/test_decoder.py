"""The baseline's Core ML decoder packages against BaselineDecoder, the PyTorch module they were converted from.

Both get identical inputs: HF's encoder output (padded to the fixed frame count, with its mask), not the encoder
package's, so a failure here can only be the decoder's. Each step they get the tokens HF's generate() chose so far.
tests/pytorch/baseline/test_correctness.py proved BaselineDecoder matches HF, so any difference here comes from
conversion or precision.

    .venv/bin/python -m pytest tests/coreml/baseline/test_decoder.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.versions.baseline.coreml import predict_logits
from moonshine_coreml.versions.baseline.pytorch import ENCODER_FRAME_COUNT, MAX_DECODER_TOKEN_COUNT

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)

# float32 checks the conversion, so it gets the PyTorch tests' bar: float32 rounding gives differences around 5e-5,
# while the logits themselves range over tens.
FLOAT32_MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3
# float16 measures precision loss. A starting bar, from ~/moonshine-coreml-conversion, applied to every single step.
FLOAT16_MIN_ALLOWED_STEP_COSINE = 0.999


@dataclass(frozen=True)
class DecoderComparison:
    """One signal's steps through BaselineDecoder and through each Core ML decoder converted from it, on identical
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
def test_matches_baseline_decoder_at_the_longest_token_input(
    baseline_decoder, coreml_decoders_by_precision, precision_name
):
    # The decoder was traced with 4 tokens and converted to take 1 to MAX_DECODER_TOKEN_COUNT. Real clips stop well
    # short of the cap, so random tokens and frames check the top of that range, as the PyTorch tests do.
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

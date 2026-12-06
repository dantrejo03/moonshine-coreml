"""V1's Core ML packages: each against the PyTorch module it was converted from, then joined against HF's generate().

Each package gets the same input as its PyTorch module, never another package's output: the encoder gets Embedder's
frames, and the decoder HF's encoder frames with the tokens generate() chose so far. tests/pytorch/v1 proved the
PyTorch modules match HF, so any difference here comes from conversion or precision. The joined transcriber has to give
generate()'s exact tokens.

    .venv/bin/python -m pytest tests/coreml/v1/test_correctness.py -s   # -s prints each signal's numbers
"""

from dataclasses import dataclass

import coremltools
import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.versions.v1.coreml import (
    DECODER_PACKAGE_NAME,
    EMBEDDER_PACKAGE_NAME,
    WHOLE_RECORDING_ENCODER_PACKAGE_NAME,
    TranscriberV1WholeRecording,
    load_v1_package,
    predict_encoder_frames,
    predict_logits,
    predict_normalized_audio_frames,
)
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.versions.v1.pytorch_support import (
    ENCODER_FRAME_COUNT,
    MAX_DECODER_TOKEN_COUNT,
    prepare_encoder_inputs,
)
from moonshine_coreml.versions.v1.pytorch import Decoder, Embedder, Encoder

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)
PACKAGE_NAMES = [EMBEDDER_PACKAGE_NAME, WHOLE_RECORDING_ENCODER_PACKAGE_NAME, DECODER_PACKAGE_NAME]

# The bars of tests/coreml/baseline/test_encoder.py and test_decoder.py. float32 checks the conversion. float16
# measures precision loss, on every single frame and step: a whole-clip cosine can hide a few bad quiet frames.
FLOAT32_MAX_ALLOWED_DIFFERENCE = 1e-3
FLOAT16_MIN_ALLOWED_COSINE = 0.999


# Every precision is loaded up front, so pytest never reloads a package between signals: see
# tests/coreml/baseline/conftest.py.
@pytest.fixture(scope="session")
def v1_packages() -> dict[tuple[str, str], coremltools.models.MLModel]:
    return {
        (package_name, precision_name): load_v1_package(package_name, precision_name)
        for package_name in PACKAGE_NAMES
        for precision_name in PRECISION_NAMES
    }


@pytest.fixture(scope="module")
def decoder_v1(reference_model_and_tokenizer) -> Decoder:
    model, _ = reference_model_and_tokenizer
    return Decoder(model).eval()


@dataclass(frozen=True)
class EncoderSideReference:
    """One signal through Embedder and Encoder, the PyTorch modules."""

    audio_input: numpy.ndarray
    encoder_frame_mask: numpy.ndarray
    normalized_audio_frames: numpy.ndarray  # float32 [1, 7000, 80]
    encoder_frames: numpy.ndarray  # float32 [1, ENCODER_FRAME_COUNT, 320]


@pytest.fixture(scope="module")
def encoder_side_reference(reference_model_and_tokenizer, test_audio_samples) -> EncoderSideReference:
    model, _ = reference_model_and_tokenizer
    embedder_v1, whole_recording_encoder = Embedder(model).eval(), Encoder(model).eval()
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        normalized_audio_frames = embedder_v1(audio_input)
        encoder_frames = whole_recording_encoder(normalized_audio_frames, encoder_frame_mask)
    return EncoderSideReference(
        audio_input.numpy(), encoder_frame_mask.numpy(), normalized_audio_frames.numpy(), encoder_frames.numpy()
    )


def describe_and_check_rows(
    label: str, precision_name: str, coreml_rows: numpy.ndarray, pytorch_rows: numpy.ndarray
) -> None:
    """Prints the numbers for rows (frames, or a step's logits) [row count, row width], then asserts the precision's
    bar."""
    largest_difference = float(numpy.abs(coreml_rows - pytorch_rows).max())
    row_cosines = cosine_per_row(coreml_rows, pytorch_rows)
    worst_row = int(numpy.argmin(row_cosines))  # the first NaN, if there is one
    print(
        f"\n  {label}: {len(pytorch_rows)} rows, max abs {largest_difference:.2e}, "
        f"worst cosine {row_cosines[worst_row]:.6f} at row {worst_row}"
    )
    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_DIFFERENCE
    else:
        assert row_cosines[worst_row] >= FLOAT16_MIN_ALLOWED_COSINE


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_embedder_frames_match_embedder_v1(v1_packages, encoder_side_reference, precision_name, request):
    coreml_frames = predict_normalized_audio_frames(
        v1_packages[EMBEDDER_PACKAGE_NAME, precision_name], encoder_side_reference.audio_input
    )[0]
    pytorch_frames = encoder_side_reference.normalized_audio_frames[0]
    assert coreml_frames.shape == pytorch_frames.shape
    assert numpy.isfinite(coreml_frames).all()
    # Silent frames, padding included, are exactly zero, so they have no direction to compare.
    is_silent_frame = (pytorch_frames == 0).all(axis=-1)
    assert (coreml_frames[is_silent_frame] == 0).all()
    if not is_silent_frame.all():
        describe_and_check_rows(
            request.node.callspec.id,
            precision_name,
            coreml_frames[~is_silent_frame],
            pytorch_frames[~is_silent_frame],
        )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_encoder_frames_match_whole_recording_encoder(v1_packages, encoder_side_reference, precision_name, request):
    coreml_frames = predict_encoder_frames(
        v1_packages[WHOLE_RECORDING_ENCODER_PACKAGE_NAME, precision_name],
        encoder_side_reference.normalized_audio_frames,
        encoder_side_reference.encoder_frame_mask,
    )[0]
    # The decoder masks padding frames out, but a NaN there would still leak through as NaN x 0 = NaN.
    assert numpy.isfinite(coreml_frames).all()
    real_frame_count = int(encoder_side_reference.encoder_frame_mask.sum())
    describe_and_check_rows(
        request.node.callspec.id,
        precision_name,
        coreml_frames[:real_frame_count],
        encoder_side_reference.encoder_frames[0, :real_frame_count],
    )


def check_same_token_at_every_step(coreml_logits: numpy.ndarray, pytorch_logits: numpy.ndarray) -> None:
    """Every step's highest-scoring token is the same: that token is what greedy decoding feeds back next."""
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


@pytest.fixture(scope="module")
def decoder_v1_logits_per_step(decoder_v1, generate_reference) -> numpy.ndarray:
    """float32 [step count, vocabulary], from the PyTorch decoder."""
    with torch.no_grad():
        return numpy.stack([
            decoder_v1(
                generate_reference.token_ids[:, : step_index + 1],
                generate_reference.encoder_frames,
                generate_reference.encoder_frame_mask,
            )[0].numpy()
            for step_index in range(len(generate_reference.logits_per_step))
        ])


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_logits_match_decoder_v1_at_every_step(
    v1_packages, decoder_v1_logits_per_step, generate_reference, precision_name, request
):
    coreml_logits_per_step = numpy.stack([
        predict_logits(
            v1_packages[DECODER_PACKAGE_NAME, precision_name],
            generate_reference.token_ids[:, : step_index + 1].numpy(),
            generate_reference.encoder_frames.numpy(),
            generate_reference.encoder_frame_mask.numpy(),
        )[0]
        for step_index in range(len(decoder_v1_logits_per_step))
    ])
    describe_and_check_rows(
        request.node.callspec.id, precision_name, coreml_logits_per_step, decoder_v1_logits_per_step
    )
    check_same_token_at_every_step(coreml_logits_per_step, decoder_v1_logits_per_step)


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_matches_decoder_v1_at_the_longest_token_input(v1_packages, decoder_v1, precision_name):
    # The decoder was traced with 4 tokens and converted to take 1 to MAX_DECODER_TOKEN_COUNT. Real clips stop well
    # short of the cap, so random tokens and frames check the top of that range.
    generator = torch.Generator().manual_seed(0)
    hidden_size = decoder_v1.decoder.config.encoder_config.hidden_size
    vocabulary_size = decoder_v1.proj_out.out_features
    token_ids = torch.randint(3, vocabulary_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator, dtype=torch.int32)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        pytorch_logits = decoder_v1(token_ids, encoder_frames, encoder_frame_mask).numpy()
    coreml_logits = predict_logits(
        v1_packages[DECODER_PACKAGE_NAME, precision_name],
        token_ids.numpy(),
        encoder_frames.numpy(),
        encoder_frame_mask.numpy(),
    )
    describe_and_check_rows(
        f"{precision_name}-{MAX_DECODER_TOKEN_COUNT} random tokens", precision_name, coreml_logits, pytorch_logits
    )
    check_same_token_at_every_step(coreml_logits, pytorch_logits)


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_transcriber_token_ids_match_generate(
    v1_packages, reference_model_and_tokenizer, generate_reference, test_audio_samples, precision_name
):
    _, tokenizer = reference_model_and_tokenizer
    transcriber = TranscriberV1WholeRecording(
        *(v1_packages[package_name, precision_name] for package_name in PACKAGE_NAMES), tokenizer
    )
    coreml_token_ids = transcriber.transcribe_token_ids(test_audio_samples)
    hugging_face_token_ids = generate_reference.token_ids[0].tolist()
    assert coreml_token_ids == hugging_face_token_ids, (
        f"\n  Core ML: {tokenizer.decode(coreml_token_ids, skip_special_tokens=True)}"
        f"\n  HF:      {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )

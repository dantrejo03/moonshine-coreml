"""V1's chunked Core ML encoders against their PyTorch modules, then joined with V1's decoder against HF's generate().

Each package is joined by the same function that joins its PyTorch module, and gets the PyTorch embedder's frames, so a
difference here comes from conversion or precision. The float16 packages hand their own float16 state on.

    .venv/bin/python -m pytest tests/coreml/v1/test_chunk_encoders.py -s   # -s prints each signal's numbers
"""

import collections
from collections.abc import Callable
from dataclasses import dataclass

import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.versions.v1.coreml import (
    DECODER_PACKAGE_NAME,
    CACHED_CHUNK_ENCODER_PACKAGE_NAME,
    OVERLAPPING_CHUNK_ENCODER_PACKAGE_NAME,
    CoreMLOverlappingChunkEncoder,
    CoreMLCachedChunkEncoder,
    load_v1_package,
    predict_logits,
)
from moonshine_coreml.decoding import greedy_decode
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.reference.hugging_face_model import max_token_count_for_audio
from moonshine_coreml.versions.v1.pytorch_support import ENCODER_FRAME_COUNT, prepare_encoder_inputs
from moonshine_coreml.versions.v1.pytorch import (
    CachedChunkEncoder,
    Embedder,
    OverlappingChunkEncoder,
    encode_with_cache,
    encode_with_overlap,
)

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)

# The bars of tests/coreml/v1/test_correctness.py.
FLOAT32_MAX_ALLOWED_DIFFERENCE = 1e-3
FLOAT16_MIN_ALLOWED_COSINE = 0.999


@dataclass(frozen=True)
class ChunkedEncoder:
    package_name: str
    pytorch_class: type[torch.nn.Module]
    coreml_class: type
    encode: Callable


ENCODERS = {
    "overlapping_chunks": ChunkedEncoder(
        OVERLAPPING_CHUNK_ENCODER_PACKAGE_NAME, OverlappingChunkEncoder, CoreMLOverlappingChunkEncoder, encode_with_overlap
    ),
    "cached_chunks": ChunkedEncoder(
        CACHED_CHUNK_ENCODER_PACKAGE_NAME, CachedChunkEncoder, CoreMLCachedChunkEncoder, encode_with_cache
    ),
}


# Every precision is loaded up front, so pytest never reloads a package between signals: see
# tests/coreml/baseline/conftest.py.
@pytest.fixture(scope="session")
def coreml_encoders() -> dict[tuple[str, str], CoreMLOverlappingChunkEncoder | CoreMLCachedChunkEncoder]:
    return {
        (encoder_name, precision_name): encoder.coreml_class.load(precision_name)
        for encoder_name, encoder in ENCODERS.items()
        for precision_name in PRECISION_NAMES
    }


@pytest.fixture(scope="session")
def coreml_decoders() -> dict:
    return {name: load_v1_package(DECODER_PACKAGE_NAME, name) for name in PRECISION_NAMES}


@pytest.fixture(scope="module")
def pytorch_modules(reference_model_and_tokenizer) -> dict[str, torch.nn.Module]:
    model, _ = reference_model_and_tokenizer
    return {name: encoder.pytorch_class(model).eval() for name, encoder in ENCODERS.items()}


@dataclass(frozen=True)
class EncoderInput:
    channels_first_audio_frames: torch.Tensor  # [1, 80, 1, 7000]
    real_frame_count: int


@pytest.fixture(scope="module")
def encoder_input(reference_model_and_tokenizer, test_audio_samples) -> EncoderInput:
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        audio_frames = Embedder(reference_model_and_tokenizer[0]).eval()(audio_input)
    return EncoderInput(audio_frames.transpose(1, 2).unsqueeze(2), int(encoder_frame_mask.sum()))


def encode(encoder_name: str, encoder, encoder_input: EncoderInput) -> numpy.ndarray:
    """float32 [real frame count, 320]."""
    with torch.no_grad():
        frames = ENCODERS[encoder_name].encode(
            encoder, encoder_input.channels_first_audio_frames, encoder_input.real_frame_count
        )
    return frames[0, :, 0].T.numpy()


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
@pytest.mark.parametrize("encoder_name", list(ENCODERS))
def test_frames_match_pytorch(coreml_encoders, pytorch_modules, encoder_input, encoder_name, precision_name, request):
    coreml_frames = encode(encoder_name, coreml_encoders[encoder_name, precision_name], encoder_input)
    pytorch_frames = encode(encoder_name, pytorch_modules[encoder_name], encoder_input)
    assert coreml_frames.shape == pytorch_frames.shape
    assert numpy.isfinite(coreml_frames).all()
    largest_difference = float(numpy.abs(coreml_frames - pytorch_frames).max())
    frame_cosines = cosine_per_row(coreml_frames, pytorch_frames)
    worst_frame = int(numpy.argmin(frame_cosines))
    print(
        f"\n  {request.node.callspec.id}: {len(pytorch_frames)} frames, max abs {largest_difference:.2e}, "
        f"worst cosine {frame_cosines[worst_frame]:.6f} at frame {worst_frame}"
    )
    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_DIFFERENCE
    else:
        assert frame_cosines[worst_frame] >= FLOAT16_MIN_ALLOWED_COSINE


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
@pytest.mark.parametrize("encoder_name", list(ENCODERS))
def test_token_ids_match_generate(
    coreml_encoders,
    coreml_decoders,
    encoder_input,
    generate_reference,
    test_audio_samples,
    reference_model_and_tokenizer,
    encoder_name,
    precision_name,
):
    frames = encode(encoder_name, coreml_encoders[encoder_name, precision_name], encoder_input)
    encoder_frames = numpy.zeros((1, ENCODER_FRAME_COUNT, frames.shape[1]), dtype=numpy.float32)
    encoder_frames[0, : len(frames)] = frames
    encoder_frame_mask = (numpy.arange(ENCODER_FRAME_COUNT)[None, :] < len(frames)).astype(numpy.int32)
    coreml_token_ids = greedy_decode(
        lambda token_ids: predict_logits(
            coreml_decoders[precision_name], token_ids, encoder_frames, encoder_frame_mask
        ),
        max_token_count_for_audio(len(test_audio_samples)),
    )
    _, tokenizer = reference_model_and_tokenizer
    hugging_face_token_ids = generate_reference.token_ids[0].tolist()
    assert coreml_token_ids == hugging_face_token_ids, (
        f"\n  Core ML: {tokenizer.decode(coreml_token_ids, skip_special_tokens=True)}"
        f"\n  HF:      {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
@pytest.mark.parametrize("encoder_name", list(ENCODERS))
def test_package_has_the_neural_engines_operations(coreml_encoders, encoder_name, precision_name):
    # The norms are written so that coremltools fuses each into one layer_norm. The rest is what the 4D layout is for.
    specification = coreml_encoders[encoder_name, precision_name].encoder_model.get_spec()
    (function,) = specification.mlProgram.functions.values()
    (block,) = function.block_specializations.values()
    operation_counts = collections.Counter(operation.type for operation in block.operations)
    assert operation_counts["layer_norm"] == 13
    assert operation_counts["conv"] == 39
    assert operation_counts["transpose"] == 6
    # cast: the inputs and outputs are already in the package's precision.
    for operation_type in ["reshape", "linear", "logical_and", "cast", "silu", "asinh"]:
        assert operation_counts[operation_type] == 0, operation_type

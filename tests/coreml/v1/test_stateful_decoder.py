"""V1's own decoder in Core ML, with the cross-attention cache off and on: each package against its PyTorch module, then
joined with V1's encoder against HF's generate().

Both get HF's encoder frames and generate()'s tokens, one per step, so a difference comes from conversion or precision.
tests/pytorch/v1/test_stateful_decoder.py proved the PyTorch module matches HF. float32 is the package that is given its
self-attention cache, float16 the one that keeps it in state. Signals are the ones up to 15 s.

    .venv/bin/python -m pytest tests/coreml/v1/test_stateful_decoder.py -s   # -s prints each signal's numbers
"""

import numpy
import pytest
import torch

from moonshine_coreml.evaluation.comparison import cosine_per_row
from moonshine_coreml.versions.v1.coreml import (
    EMBEDDER_PACKAGE_NAME,
    CoreMLDecoder,
    CoreMLCachedChunkEncoder,
    TranscriberV1Stateful,
    load_v1_package,
)
from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.versions.v1.pytorch import StatefulDecoder
from moonshine_coreml.versions.v1.pytorch_support import (
    DECODER_FRAME_COUNT,
    DECODER_STEP_COUNT,
    make_cross_attention_input,
    make_rotary_tables,
    prepare_decoder_inputs,
    run_decoder_steps,
)

# The bars of tests/coreml/v1/test_correctness.py.
FLOAT32_MAX_ALLOWED_DIFFERENCE = 1e-3
FLOAT16_MIN_ALLOWED_COSINE = 0.999

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)
EVERY_PRECISION = pytest.mark.parametrize("precision_name", PRECISION_NAMES)
CACHE_SETTINGS = pytest.mark.parametrize("uses_cross_attention_cache", [False, True], ids=["cache off", "cache on"])


@pytest.fixture(scope="module")
def model(reference_model_and_tokenizer):
    return reference_model_and_tokenizer[0]


# Every precision is loaded up front, so pytest never reloads a package between signals: see
# tests/coreml/baseline/conftest.py.
@pytest.fixture(scope="module")
def coreml_decoders(model) -> dict[tuple[str, bool], CoreMLDecoder]:
    return {
        (precision_name, uses_cross_attention_cache): CoreMLDecoder.load(
            model, precision_name, uses_cross_attention_cache
        )
        for precision_name in PRECISION_NAMES
        for uses_cross_attention_cache in (False, True)
    }


@pytest.fixture(scope="module")
def audio_side_packages() -> dict:
    return {
        precision_name: (
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name), CoreMLCachedChunkEncoder.load(precision_name)
        )
        for precision_name in PRECISION_NAMES
    }


def prepare(model, encoder_frames, uses_cross_attention_cache):
    with torch.no_grad():
        prepared = prepare_decoder_inputs(model, encoder_frames)
        return prepared.cross_attention_mask, make_cross_attention_input(model, prepared, uses_cross_attention_cache)


def pytorch_logits_per_step(model, token_ids, clip_inputs, uses_cross_attention_cache) -> numpy.ndarray:
    decoder = StatefulDecoder(model, uses_cross_attention_cache).eval()
    return torch.cat(list(run_decoder_steps(decoder, token_ids, make_rotary_tables(model), *clip_inputs))).numpy()


def coreml_logits_per_step(coreml_decoder: CoreMLDecoder, token_ids, clip_inputs) -> numpy.ndarray:
    score_next_token = coreml_decoder.begin_clip(*clip_inputs)
    return numpy.concatenate([score_next_token(token_id, position) for position, token_id in enumerate(token_ids)])


def check_logits(label: str, precision_name: str, coreml_logits: numpy.ndarray, pytorch_logits: numpy.ndarray) -> None:
    """Prints the numbers, then asserts the precision's bar and the same token on every step."""
    assert numpy.isfinite(coreml_logits).all()
    largest_difference = float(numpy.abs(coreml_logits - pytorch_logits).max())
    cosines = cosine_per_row(coreml_logits, pytorch_logits)
    worst_step = int(numpy.argmin(cosines))
    print(f"\n  {label}: {len(cosines)} steps, max abs {largest_difference:.2e}, "
          f"worst cosine {cosines[worst_step]:.6f} at step {worst_step}")
    if precision_name == "float32":
        assert largest_difference <= FLOAT32_MAX_ALLOWED_DIFFERENCE
    else:
        assert cosines[worst_step] >= FLOAT16_MIN_ALLOWED_COSINE
    coreml_picks, pytorch_picks = coreml_logits.argmax(axis=-1), pytorch_logits.argmax(axis=-1)
    for step in numpy.flatnonzero(coreml_picks != pytorch_picks):
        pytorch_gap = pytorch_logits[step, pytorch_picks[step]] - pytorch_logits[step, coreml_picks[step]]
        pytest.fail(f"step {step}: Core ML picks {coreml_picks[step]}, PyTorch {pytorch_picks[step]}, "
                    f"which PyTorch scored {pytorch_gap:.3f} higher")


@CACHE_SETTINGS
@EVERY_PRECISION
def test_logits_match_pytorch_at_every_step(
    model, coreml_decoders, generate_reference_up_to_15_seconds, precision_name, uses_cross_attention_cache, request
):
    reference = generate_reference_up_to_15_seconds
    real_frames = reference.encoder_frames[:, : int(reference.encoder_frame_mask.sum())]
    token_ids = reference.token_ids[0, : len(reference.logits_per_step)].tolist()
    clip_inputs = prepare(model, real_frames, uses_cross_attention_cache)
    check_logits(
        request.node.callspec.id,
        precision_name,
        coreml_logits_per_step(coreml_decoders[precision_name, uses_cross_attention_cache], token_ids, clip_inputs),
        pytorch_logits_per_step(model, token_ids, clip_inputs, uses_cross_attention_cache),
    )


def make_random_clip(model, frame_count: int, seed: int) -> tuple[list[int], torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    token_ids = torch.randint(3, model.config.vocab_size, (DECODER_STEP_COUNT,), generator=generator).tolist()
    return token_ids, torch.randn(1, frame_count, model.model.decoder.config.hidden_size, generator=generator)


@CACHE_SETTINGS
@EVERY_PRECISION
def test_logits_match_pytorch_at_every_position(model, coreml_decoders, precision_name, uses_cross_attention_cache):
    # Real clips stop short of the cap, so random tokens fill every row.
    token_ids, encoder_frames = make_random_clip(model, DECODER_FRAME_COUNT // 3, seed=0)
    clip_inputs = prepare(model, encoder_frames, uses_cross_attention_cache)
    check_logits(
        f"{precision_name}, {DECODER_STEP_COUNT} random tokens",
        precision_name,
        coreml_logits_per_step(coreml_decoders[precision_name, uses_cross_attention_cache], token_ids, clip_inputs),
        pytorch_logits_per_step(model, token_ids, clip_inputs, uses_cross_attention_cache),
    )


@CACHE_SETTINGS
@EVERY_PRECISION
def test_an_earlier_clip_changes_nothing(model, coreml_decoders, precision_name, uses_cross_attention_cache):
    coreml_decoder = coreml_decoders[precision_name, uses_cross_attention_cache]
    token_ids, encoder_frames = make_random_clip(model, frame_count=65, seed=1)
    clip_inputs = prepare(model, encoder_frames, uses_cross_attention_cache)
    before = coreml_logits_per_step(coreml_decoder, token_ids[:10], clip_inputs)
    longer_token_ids, longer_frames = make_random_clip(model, DECODER_FRAME_COUNT, seed=2)
    coreml_logits_per_step(
        coreml_decoder, longer_token_ids, prepare(model, longer_frames, uses_cross_attention_cache)
    )
    assert numpy.array_equal(before, coreml_logits_per_step(coreml_decoder, token_ids[:10], clip_inputs))


@CACHE_SETTINGS
@EVERY_PRECISION
def test_transcriber_token_ids_match_generate(
    reference_model_and_tokenizer,
    coreml_decoders,
    audio_side_packages,
    audio_samples_up_to_15_seconds,
    generate_reference_up_to_15_seconds,
    precision_name,
    uses_cross_attention_cache,
):
    model, tokenizer = reference_model_and_tokenizer
    transcriber = TranscriberV1Stateful(
        model, *audio_side_packages[precision_name], coreml_decoders[precision_name, uses_cross_attention_cache], tokenizer
    )
    coreml_token_ids = transcriber.transcribe_token_ids(audio_samples_up_to_15_seconds)
    hugging_face_token_ids = generate_reference_up_to_15_seconds.token_ids[0].tolist()
    assert coreml_token_ids == hugging_face_token_ids, (
        f"\n  Core ML: {tokenizer.decode(coreml_token_ids, skip_special_tokens=True)}"
        f"\n  HF:      {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )


@pytest.mark.parametrize("extra_sample_count", [1, 16_000], ids=["1 sample over", "1 s over"])
def test_audio_past_15_seconds_raises(
    reference_model_and_tokenizer, coreml_decoders, audio_side_packages, extra_sample_count
):
    model, tokenizer = reference_model_and_tokenizer
    transcriber = TranscriberV1Stateful(model, *audio_side_packages["float16"], coreml_decoders["float16", True], tokenizer)
    with pytest.raises(ValueError, match="15 s"):
        transcriber.transcribe_token_ids(numpy.zeros(15 * 16_000 + extra_sample_count, dtype=numpy.float32))

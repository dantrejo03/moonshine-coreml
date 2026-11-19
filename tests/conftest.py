"""Shared test fixtures.

The model loads once per test run, with window B set. HF's reference and our pieces share its weights.
Clip sets:
  unit tests         5 clips from the shortest (1.3 s) to the longest (35 s) in test-clean
  integration tests  every 50th clip (53), across all speakers
"""

import numpy
import pytest
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW, lookahead_layer_indices, set_encoder_window
from moonshine_coreml.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.librispeech import (
    load_audio_samples,
    load_librispeech_test_clean_utterances,
    select_utterances_spread_by_length,
)
from moonshine_coreml.pytorch.decoder import NaiveDecoder
from moonshine_coreml.pytorch.encoder import NaiveEncoder
from moonshine_coreml.pytorch.pipeline import build_naive_pytorch_pipeline

TEST_CLEAN_UTTERANCES = load_librispeech_test_clean_utterances()
# The shortest clip is where padding mistakes show up most; the longest nearly fills the fixed 35 s input.
UNIT_TEST_UTTERANCES = select_utterances_spread_by_length(TEST_CLEAN_UTTERANCES, count=5)
INTEGRATION_TEST_UTTERANCES = TEST_CLEAN_UTTERANCES[::50]


@pytest.fixture(scope="session")
def reference_model_and_tokenizer() -> tuple[MoonshineStreamingForConditionalGeneration, AutoTokenizer]:
    """HF's model with window B: what every test is compared against, directly or through the tier above."""
    model, tokenizer = load_model_and_tokenizer()
    set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
    return model, tokenizer


@pytest.fixture(scope="session")
def naive_pytorch_encoder_and_decoder(reference_model_and_tokenizer) -> tuple[NaiveEncoder, NaiveDecoder]:
    model, _ = reference_model_and_tokenizer
    return build_naive_pytorch_pipeline(model)


@pytest.fixture(params=UNIT_TEST_UTTERANCES, ids=lambda utterance: utterance.utterance_id)
def unit_test_audio_samples(request) -> numpy.ndarray:
    return load_audio_samples(request.param.audio_path)


@pytest.fixture(params=INTEGRATION_TEST_UTTERANCES, ids=lambda utterance: utterance.utterance_id)
def integration_test_audio_samples(request) -> numpy.ndarray:
    return load_audio_samples(request.param.audio_path)

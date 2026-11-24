"""Shared test fixtures.

The HF model loads once per test run, with window B set. HF's reference and our modules share its weights.

Test signals, one set for every test:
  - 5 clips spread by length, from the shortest (1.3 s) to the longest (35 s) in test-clean. The shortest is where
    padding mistakes show up most; the longest nearly fills the fixed 35 s encoder input.
  - every 50th test-clean clip (53), across all speakers.
  - 5 s of silence and of faint noise: unusual input, where numeric problems show up first.
"""

from dataclasses import dataclass

import numpy
import pytest
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW, lookahead_layer_indices, set_encoder_window
from moonshine_coreml.hugging_face_model import (
    SAMPLE_RATE,
    load_model_and_tokenizer,
    max_token_count_for_audio,
    prepare_hugging_face_inputs,
)
from moonshine_coreml.librispeech import (
    load_audio_samples,
    load_librispeech_test_clean_utterances,
    select_utterances_spread_by_length,
)
from moonshine_coreml.pytorch.cross_attention_cache import (
    CrossAttentionCacheBuilder,
    CrossAttentionCachedDecoder,
    PaddedCrossAttentionCacheBuilder,
)
from moonshine_coreml.pytorch.decoder import BaselineDecoder
from moonshine_coreml.pytorch.encoder import ENCODER_FRAME_COUNT, BaselineEncoder
from moonshine_coreml.pytorch.self_attention_cache import SelfAttentionCachedDecoder

QUIET_SIGNAL_SECONDS = 5
# Faint noise levels, as standard deviations of the samples. Speech in test-clean peaks around 0.1 to 1.
QUIET_NOISE_STANDARD_DEVIATIONS = [1e-4, 1e-3]


def make_quiet_signals() -> dict[str, numpy.ndarray]:
    sample_count = QUIET_SIGNAL_SECONDS * SAMPLE_RATE
    random_number_generator = numpy.random.default_rng(seed=0)
    quiet_signals = {"silence": numpy.zeros(sample_count, dtype=numpy.float32)}
    for standard_deviation in QUIET_NOISE_STANDARD_DEVIATIONS:
        noise = random_number_generator.standard_normal(sample_count) * standard_deviation
        quiet_signals[f"noise_{standard_deviation:g}"] = noise.astype(numpy.float32)
    return quiet_signals


TEST_CLEAN_UTTERANCES = load_librispeech_test_clean_utterances()
TEST_UTTERANCES_BY_ID = {
    utterance.utterance_id: utterance
    for utterance in select_utterances_spread_by_length(TEST_CLEAN_UTTERANCES, count=5) + TEST_CLEAN_UTTERANCES[::50]
}
QUIET_SIGNALS = make_quiet_signals()
TEST_SIGNAL_NAMES = list(TEST_UTTERANCES_BY_ID) + list(QUIET_SIGNALS)


@pytest.fixture(scope="session")
def reference_model_and_tokenizer() -> tuple[MoonshineStreamingForConditionalGeneration, AutoTokenizer]:
    """HF's model with window B: what every test is compared against."""
    model, tokenizer = load_model_and_tokenizer()
    set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
    return model, tokenizer


@pytest.fixture(scope="session")
def baseline_encoder(reference_model_and_tokenizer) -> BaselineEncoder:
    model, _ = reference_model_and_tokenizer
    return BaselineEncoder(model).eval()


@pytest.fixture(scope="session")
def baseline_decoder(reference_model_and_tokenizer) -> BaselineDecoder:
    model, _ = reference_model_and_tokenizer
    return BaselineDecoder(model).eval()


@pytest.fixture(scope="session")
def cross_attention_cache_builder(reference_model_and_tokenizer) -> CrossAttentionCacheBuilder:
    model, _ = reference_model_and_tokenizer
    return CrossAttentionCacheBuilder(model).eval()


@pytest.fixture(scope="session")
def padded_cross_attention_cache_builder(reference_model_and_tokenizer) -> PaddedCrossAttentionCacheBuilder:
    model, _ = reference_model_and_tokenizer
    return PaddedCrossAttentionCacheBuilder(model).eval()


@pytest.fixture(scope="session")
def cross_attention_cached_decoder(reference_model_and_tokenizer) -> CrossAttentionCachedDecoder:
    model, _ = reference_model_and_tokenizer
    return CrossAttentionCachedDecoder(model).eval()


@pytest.fixture(scope="session")
def self_attention_cached_decoder(reference_model_and_tokenizer) -> SelfAttentionCachedDecoder:
    model, _ = reference_model_and_tokenizer
    return SelfAttentionCachedDecoder(model).eval()


# Session-scoped, so fixtures that run HF on a signal can be cached per signal and shared by several tests.
@pytest.fixture(scope="session", params=TEST_SIGNAL_NAMES)
def test_audio_samples(request) -> numpy.ndarray:
    if request.param in QUIET_SIGNALS:
        return QUIET_SIGNALS[request.param]
    return load_audio_samples(TEST_UTTERANCES_BY_ID[request.param].audio_path)


@dataclass(frozen=True)
class GenerateReference:
    """What HF produced for one signal: its encoder frames as the decoder's input, and generate()'s choices."""

    encoder_frames: torch.Tensor  # [1, ENCODER_FRAME_COUNT, 320], HF's real frames then zeros
    encoder_frame_mask: torch.Tensor  # int32 [1, ENCODER_FRAME_COUNT]
    token_ids: torch.Tensor  # int32 [1, token count], the start token then generate()'s picks
    logits_per_step: tuple[torch.Tensor, ...]  # step i: scores after the first i + 1 tokens, [1, vocabulary]
    # generate()'s self-attention cache when it finished, each [layer_count, head_count, step count, head_dim]: slot i
    # holds what step i stored for the token at position i.
    self_attention_keys: torch.Tensor
    self_attention_values: torch.Tensor


@pytest.fixture(scope="module")
def generate_reference(reference_model_and_tokenizer, test_audio_samples) -> GenerateReference:
    model, _ = reference_model_and_tokenizer
    input_values, attention_mask = prepare_hugging_face_inputs(test_audio_samples)
    with torch.no_grad():
        hugging_face_frames = model.model.encoder(input_values, attention_mask=attention_mask).last_hidden_state
        generation = model.generate(
            input_values,
            attention_mask=attention_mask,
            max_length=max_token_count_for_audio(len(test_audio_samples)),
            output_logits=True,
            return_dict_in_generate=True,
        )
    real_frame_count = hugging_face_frames.shape[1]
    encoder_frames = torch.zeros(1, ENCODER_FRAME_COUNT, hugging_face_frames.shape[2])
    encoder_frames[:, :real_frame_count] = hugging_face_frames
    encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    encoder_frame_mask[:, :real_frame_count] = 1
    self_attention_cache_layers = generation.past_key_values.self_attention_cache.layers
    return GenerateReference(
        encoder_frames,
        encoder_frame_mask,
        generation.sequences.to(torch.int32),
        generation.logits,
        torch.cat([layer.keys for layer in self_attention_cache_layers]),
        torch.cat([layer.values for layer in self_attention_cache_layers]),
    )

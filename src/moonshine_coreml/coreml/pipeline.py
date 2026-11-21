"""The Core ML packages joined into transcribers: audio in, text out, with HF generate()'s greedy loop.

    from moonshine_coreml.coreml.pipeline import BaselineTranscriber, CrossAttentionCacheTranscriber
    transcriber = CrossAttentionCacheTranscriber.load("float16")
    transcriber.transcribe(audio_samples)

BaselineTranscriber is stage 5's: the decoder projects the encoder frames again on every step.
CrossAttentionCacheTranscriber is stage 7's: a builder turns the frames into each decoder layer's cross-attention keys
and values once, and the decoder reads them on every step.

Harnesses for running the packages from Python. Their reference is HF's full model (tests/coreml/test_pipeline.py,
scripts/evaluate_coreml_pipeline.py); the Swift loops are checked against the same HF outputs, not against these.
"""

from collections.abc import Callable
from dataclasses import dataclass

import coremltools
import numpy
from transformers import AutoTokenizer

from moonshine_coreml.coreml.prediction import (
    load_cross_attention_cache_builder,
    load_cross_attention_cached_decoder,
    load_decoder,
    load_encoder,
    predict_cross_attention_cache,
    predict_encoder_frames,
    predict_logits,
    predict_logits_from_cross_attention_cache,
)
from moonshine_coreml.hugging_face_model import (
    END_OF_TRANSCRIPT_TOKEN_ID,
    START_OF_TRANSCRIPT_TOKEN_ID,
    load_tokenizer,
    max_token_count_for_audio,
)
from moonshine_coreml.pytorch.encoder import prepare_encoder_inputs


def greedy_decode(score_next_token: Callable[[numpy.ndarray], numpy.ndarray], max_token_count: int) -> list[int]:
    """generate()'s greedy loop, counted the same way. Starting from the start token, score_next_token gets every token
    so far (int32 [1, token_count]) and returns the scores for the next one ([1, vocabulary_size]), and the highest
    score is appended. The loop stops after appending the end token, or when the transcript reaches max_token_count
    (start token included, as generate()'s max_length counts it). The model's generation config changes no scores, so
    the highest raw score is generate()'s pick."""
    token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
    while len(token_ids) < max_token_count:
        logits = score_next_token(numpy.array([token_ids], dtype=numpy.int32))
        next_token_id = int(logits[0].argmax())  # the first of equal highest scores, as torch.argmax picks
        token_ids.append(next_token_id)
        if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
            break
    return token_ids


@dataclass(frozen=True)
class BaselineTranscriber:
    encoder_model: coremltools.models.MLModel
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "BaselineTranscriber":
        return cls(load_encoder(precision_name), load_decoder(precision_name), load_tokenizer())

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """The encoder runs once; then every step, the decoder gets every token so far and the encoder frames."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        encoder_frames = predict_encoder_frames(self.encoder_model, audio_input, encoder_frame_mask)
        return greedy_decode(
            lambda token_ids: predict_logits(self.decoder_model, token_ids, encoder_frames, encoder_frame_mask),
            max_token_count_for_audio(len(audio_samples)),
        )

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)


@dataclass(frozen=True)
class CrossAttentionCacheTranscriber:
    encoder_model: coremltools.models.MLModel  # the baseline's encoder package
    cross_attention_cache_builder_model: coremltools.models.MLModel
    cross_attention_cached_decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "CrossAttentionCacheTranscriber":
        return cls(
            load_encoder(precision_name),
            load_cross_attention_cache_builder(precision_name),
            load_cross_attention_cached_decoder(precision_name),
            load_tokenizer(),
        )

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """The encoder and the cache builder run once; then every step, the decoder gets every token so far and the
        cached keys and values."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        encoder_frames = predict_encoder_frames(self.encoder_model, audio_input, encoder_frame_mask)
        cross_attention_keys, cross_attention_values = predict_cross_attention_cache(
            self.cross_attention_cache_builder_model, encoder_frames
        )
        return greedy_decode(
            lambda token_ids: predict_logits_from_cross_attention_cache(
                self.cross_attention_cached_decoder_model,
                token_ids,
                cross_attention_keys,
                cross_attention_values,
                encoder_frame_mask,
            ),
            max_token_count_for_audio(len(audio_samples)),
        )

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)

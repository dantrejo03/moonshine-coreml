"""The Core ML baseline joined into a transcriber: audio in, text out, with HF generate()'s greedy loop.

    from moonshine_coreml.coreml.pipeline import CoreMLTranscriber
    transcriber = CoreMLTranscriber.load("float16")
    transcriber.transcribe(audio_samples)

A harness for running the packages from Python. Its reference is HF's full model (tests/coreml/test_pipeline.py,
scripts/evaluate_coreml_baseline.py); the Swift loop will be checked against the same HF outputs, not against this.
"""

from dataclasses import dataclass

import coremltools
import numpy
from transformers import AutoTokenizer

from moonshine_coreml.coreml.prediction import load_decoder, load_encoder, predict_encoder_frames, predict_logits
from moonshine_coreml.hugging_face_model import (
    END_OF_TRANSCRIPT_TOKEN_ID,
    START_OF_TRANSCRIPT_TOKEN_ID,
    load_tokenizer,
    max_token_count_for_audio,
)
from moonshine_coreml.pytorch.encoder import prepare_encoder_inputs


@dataclass(frozen=True)
class CoreMLTranscriber:
    encoder_model: coremltools.models.MLModel
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "CoreMLTranscriber":
        return cls(load_encoder(precision_name), load_decoder(precision_name), load_tokenizer())

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """generate()'s greedy loop, counted the same way. The encoder runs once. Then, starting from the start token,
        the decoder scores the next token given every token so far, and the highest score is appended. The loop stops
        after appending the end token, or when the transcript reaches max_token_count_for_audio (start token
        included, as generate()'s max_length counts it). The model's generation config changes no scores, so the
        highest raw score is generate()'s pick."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        encoder_frames = predict_encoder_frames(self.encoder_model, audio_input, encoder_frame_mask)
        max_token_count = max_token_count_for_audio(len(audio_samples))
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            token_ids_input = numpy.array([token_ids], dtype=numpy.int32)
            logits = predict_logits(self.decoder_model, token_ids_input, encoder_frames, encoder_frame_mask)
            next_token_id = int(logits[0].argmax())  # the first of equal highest scores, as torch.argmax picks
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)

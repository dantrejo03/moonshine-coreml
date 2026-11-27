"""V1 with encoder4 in place of encoder3: the same embedder and decoder packages, so a difference from V1's transcripts
is the encoder's.

    from moonshine_coreml.coreml.models.v1_encoder4 import TranscriberV1Encoder4
    TranscriberV1Encoder4.load("float16").transcribe(audio_samples)

The packages are V1's (coreml/models/v1.py), which converts them.
"""

from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer

from moonshine_coreml.coreml.models.v1 import (
    DECODER_PACKAGE_NAME,
    EMBEDDER_PACKAGE_NAME,
    PACKAGES_DIRECTORY,
    CoreMLEncoder4,
    convert_packages,
    load_v1_package,
    predict_normalized_audio_frames,
)
from moonshine_coreml.decoding import greedy_decode
from moonshine_coreml.reference.hugging_face_model import load_tokenizer, max_token_count_for_audio
from moonshine_coreml.versions.baseline.coreml import predict_logits
from moonshine_coreml.versions.baseline.pytorch import ENCODER_FRAME_COUNT, prepare_encoder_inputs
from moonshine_coreml.pytorch.models.v1.v1 import encode_with_overlap

__all__ = ["PACKAGES_DIRECTORY", "TranscriberV1Encoder4", "convert_packages", "load_transcriber"]


@dataclass(frozen=True)
class TranscriberV1Encoder4:
    embedder_model: coremltools.models.MLModel
    encoder: CoreMLEncoder4
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "TranscriberV1Encoder4":
        return cls(
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            CoreMLEncoder4.load(precision_name),
            load_v1_package(DECODER_PACKAGE_NAME, precision_name),
            load_tokenizer(),
        )

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """The embedder runs once, the encoder once per chunk, and the decoder once per token. The decoder gets the
        real encoder frames, then zeros, as many frames as V1's does."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        normalized_audio_frames = predict_normalized_audio_frames(self.embedder_model, audio_input)
        channels_first_audio_frames = torch.from_numpy(normalized_audio_frames).transpose(1, 2).unsqueeze(2)
        real_frame_count = int(encoder_frame_mask.sum())
        real_frames = encode_with_overlap(self.encoder, channels_first_audio_frames, real_frame_count)
        encoder_frames = numpy.zeros((1, ENCODER_FRAME_COUNT, real_frames.shape[1]), dtype=numpy.float32)
        encoder_frames[0, :real_frame_count] = real_frames[0, :, 0].T.numpy()
        return greedy_decode(
            lambda token_ids: predict_logits(self.decoder_model, token_ids, encoder_frames, encoder_frame_mask),
            max_token_count_for_audio(len(audio_samples)),
        )

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)


load_transcriber = TranscriberV1Encoder4.load

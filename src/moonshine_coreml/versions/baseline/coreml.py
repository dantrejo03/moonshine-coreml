"""The baseline in Core ML: its two packages, what goes in and out of each, and how they join into a transcriber.

    encoder: audio_samples, encoder_frame_mask             -> encoder_frames   once per clip
    decoder: token_ids, encoder_frames, encoder_frame_mask -> logits           once per token

The decoder has no cache: every step it gets every token so far, so token_ids is its only flexible shape.

    .venv/bin/python scripts/models/convert_model.py --model baseline   # about 1 min

    from moonshine_coreml.versions.baseline.coreml import BaselineTranscriber
    BaselineTranscriber.load("float16").transcribe(audio_samples)

The PyTorch modules are in pytorch.py next to this file. BaselineEncoder.swift runs the encoder package on the watch.
"""

from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.coreml_tools.conversion import MODELS_DIRECTORY, convert_module
from moonshine_coreml.coreml_tools.prediction import load_package
from moonshine_coreml.decoding import greedy_decode
from moonshine_coreml.reference.hugging_face_model import load_tokenizer, max_token_count_for_audio
from moonshine_coreml.versions.baseline.pytorch import (
    ENCODER_FRAME_COUNT,
    FIXED_AUDIO_SAMPLE_COUNT,
    MAX_DECODER_TOKEN_COUNT,
    BaselineDecoder,
    BaselineEncoder,
    prepare_encoder_inputs,
)

PACKAGES_DIRECTORY = MODELS_DIRECTORY / "baseline"
# The only package names without a version in front: the stages before the versions named them, and the watch app
# bundles them by these names.
ENCODER_PACKAGE_NAME = "encoder"
DECODER_PACKAGE_NAME = "decoder"
CONVERSION_COMMAND = "models/convert_model.py --model baseline"

# Traced with several tokens so the causal mask between them is part of what gets recorded.
DECODER_TRACE_TOKEN_COUNT = 4


def convert_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """Both baseline packages, by their names."""
    return {
        ENCODER_PACKAGE_NAME: convert_encoder(BaselineEncoder(model), precision),
        DECODER_PACKAGE_NAME: convert_decoder(BaselineDecoder(model), precision),
    }


def make_example_encoder_frame_mask() -> torch.Tensor:
    """Half real frames, half padding: tracing records operations, not values, but this keeps the example realistic."""
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    return example_encoder_frame_mask


def convert_encoder(baseline_encoder: BaselineEncoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_audio_samples = torch.randn(1, FIXED_AUDIO_SAMPLE_COUNT) * 0.1
    example_encoder_frame_mask = make_example_encoder_frame_mask()
    return convert_module(
        baseline_encoder,
        example_inputs=(example_audio_samples, example_encoder_frame_mask),
        inputs=[
            coremltools.TensorType("audio_samples", shape=example_audio_samples.shape, dtype=numpy.float32),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("encoder_frames", dtype=numpy.float32)],
        precision=precision,
    )


def convert_decoder(baseline_decoder: BaselineDecoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    hidden_size = baseline_decoder.decoder.config.encoder_config.hidden_size
    example_token_ids = torch.ones(1, DECODER_TRACE_TOKEN_COUNT, dtype=torch.int32)
    example_encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size)
    example_encoder_frame_mask = make_example_encoder_frame_mask()
    return convert_module(
        baseline_decoder,
        example_inputs=(example_token_ids, example_encoder_frames, example_encoder_frame_mask),
        inputs=[
            # The only flexible shape: the decoder gets every token so far, so its input grows each step.
            coremltools.TensorType(
                "token_ids",
                shape=(1, coremltools.RangeDim(lower_bound=1, upper_bound=MAX_DECODER_TOKEN_COUNT, default=1)),
                dtype=numpy.int32,
            ),
            coremltools.TensorType("encoder_frames", shape=example_encoder_frames.shape, dtype=numpy.float32),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("logits", dtype=numpy.float32)],
        precision=precision,
    )


def load_encoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(PACKAGES_DIRECTORY, ENCODER_PACKAGE_NAME, precision_name, CONVERSION_COMMAND)


def load_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(PACKAGES_DIRECTORY, DECODER_PACKAGE_NAME, precision_name, CONVERSION_COMMAND)


# Input and output names are the ones the convert_ functions above declare.


def predict_encoder_frames(
    encoder_model: coremltools.models.MLModel, audio_input: numpy.ndarray, encoder_frame_mask: numpy.ndarray
) -> numpy.ndarray:
    """audio_input float32 [1, FIXED_AUDIO_SAMPLE_COUNT] and encoder_frame_mask int32 [1, ENCODER_FRAME_COUNT], from
    prepare_encoder_inputs. Returns encoder_frames float32 [1, ENCODER_FRAME_COUNT, 320]."""
    return encoder_model.predict({
        "audio_samples": audio_input.astype(numpy.float32),
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["encoder_frames"]


def predict_logits(
    decoder_model: coremltools.models.MLModel,
    token_ids: numpy.ndarray,
    encoder_frames: numpy.ndarray,
    encoder_frame_mask: numpy.ndarray,
) -> numpy.ndarray:
    """token_ids int32 [1, token_count], every token so far starting with the start token. Returns logits float32
    [1, vocabulary_size], the scores for the next token."""
    return decoder_model.predict({
        "token_ids": token_ids.astype(numpy.int32),
        "encoder_frames": encoder_frames.astype(numpy.float32),
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["logits"]


@dataclass(frozen=True)
class BaselineTranscriber:
    """The packages joined: audio in, text out, with HF generate()'s greedy loop. Checked against HF's full model."""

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


load_transcriber = BaselineTranscriber.load

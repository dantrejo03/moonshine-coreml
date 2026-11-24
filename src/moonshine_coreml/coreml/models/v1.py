"""Version 1 in Core ML: its three packages, what goes in and out of each, and how they join into a transcriber.

    embedder: audio_samples                                -> normalized_audio_frames   once per clip
    encoder:  normalized_audio_frames, encoder_frame_mask  -> encoder_frames            once per clip
    decoder:  token_ids, encoder_frames, encoder_frame_mask -> logits                   once per token

    from moonshine_coreml.coreml.models.v1 import TranscriberV1
    TranscriberV1.load("float16").transcribe(audio_samples)

The shared parts are elsewhere: converting and the operation fixes in coreml/conversion.py, loading in
coreml/prediction.py, generate()'s greedy loop in coreml/pipeline.py.
"""

from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.coreml.conversion import (
    MODELS_DIRECTORY,
    convert_decoder,
    convert_module,
    make_example_encoder_frame_mask,
)
from moonshine_coreml.coreml.pipeline import greedy_decode
from moonshine_coreml.coreml.prediction import load_package, predict_logits
from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME, load_tokenizer, max_token_count_for_audio
from moonshine_coreml.pytorch.models.baseline import FIXED_AUDIO_SAMPLE_COUNT, prepare_encoder_inputs
from moonshine_coreml.pytorch.models.v1 import AUDIO_FRAME_COUNT, Decoder_V1, Embedder_V1, Encoder_V1

PACKAGES_DIRECTORY = MODELS_DIRECTORY / "v1"
# Package names start with the version because the watch app bundles packages from several directories side by side.
EMBEDDER_PACKAGE_NAME = "v1_embedder"
ENCODER_PACKAGE_NAME = "v1_encoder"
DECODER_PACKAGE_NAME = "v1_decoder"


def convert_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """Every V1 package, by its name."""
    return {
        EMBEDDER_PACKAGE_NAME: convert_embedder(Embedder_V1(model), precision),
        ENCODER_PACKAGE_NAME: convert_encoder(Encoder_V1(model), precision),
        # Decoder_V1 is BaselineDecoder, so it converts as that does and is called through predict_logits.
        DECODER_PACKAGE_NAME: convert_decoder(Decoder_V1(model), precision),
    }


def convert_embedder(embedder: Embedder_V1, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_audio_samples = torch.randn(1, FIXED_AUDIO_SAMPLE_COUNT) * 0.1
    return convert_module(
        embedder,
        example_inputs=(example_audio_samples,),
        inputs=[coremltools.TensorType("audio_samples", shape=example_audio_samples.shape, dtype=numpy.float32)],
        # Handed over in float32, as the encoder hands its frames to the decoder.
        outputs=[coremltools.TensorType("normalized_audio_frames", dtype=numpy.float32)],
        precision=precision,
    )


def convert_encoder(encoder: Encoder_V1, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_audio_frames = torch.randn(1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
    example_encoder_frame_mask = make_example_encoder_frame_mask()
    return convert_module(
        encoder,
        example_inputs=(example_audio_frames, example_encoder_frame_mask),
        inputs=[
            coremltools.TensorType("normalized_audio_frames", shape=example_audio_frames.shape, dtype=numpy.float32),
            coremltools.TensorType("encoder_frame_mask", shape=example_encoder_frame_mask.shape, dtype=numpy.int32),
        ],
        outputs=[coremltools.TensorType("encoder_frames", dtype=numpy.float32)],
        precision=precision,
    )


def load_v1_package(package_name: str, precision_name: str) -> coremltools.models.MLModel:
    return load_package(PACKAGES_DIRECTORY, package_name, precision_name, "models/convert_model.py --model v1")


def predict_normalized_audio_frames(
    embedder_model: coremltools.models.MLModel, audio_input: numpy.ndarray
) -> numpy.ndarray:
    """audio_input float32 [1, FIXED_AUDIO_SAMPLE_COUNT], from prepare_encoder_inputs. Returns normalized_audio_frames
    float32 [1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME]."""
    return embedder_model.predict({"audio_samples": audio_input})["normalized_audio_frames"]


def predict_encoder_frames(
    encoder_model: coremltools.models.MLModel, normalized_audio_frames: numpy.ndarray, encoder_frame_mask: numpy.ndarray
) -> numpy.ndarray:
    """normalized_audio_frames float32 [1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME] and encoder_frame_mask int32
    [1, ENCODER_FRAME_COUNT]. Returns encoder_frames float32 [1, ENCODER_FRAME_COUNT, 320]."""
    return encoder_model.predict(
        {"normalized_audio_frames": normalized_audio_frames, "encoder_frame_mask": encoder_frame_mask}
    )["encoder_frames"]


@dataclass(frozen=True)
class TranscriberV1:
    embedder_model: coremltools.models.MLModel
    encoder_model: coremltools.models.MLModel
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "TranscriberV1":
        return cls(
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            load_v1_package(ENCODER_PACKAGE_NAME, precision_name),
            load_v1_package(DECODER_PACKAGE_NAME, precision_name),
            load_tokenizer(),
        )

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """The embedder and the encoder run once; then every step, the decoder gets every token so far and the encoder
        frames."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        normalized_audio_frames = predict_normalized_audio_frames(self.embedder_model, audio_input)
        encoder_frames = predict_encoder_frames(self.encoder_model, normalized_audio_frames, encoder_frame_mask)
        return greedy_decode(
            lambda token_ids: predict_logits(self.decoder_model, token_ids, encoder_frames, encoder_frame_mask),
            max_token_count_for_audio(len(audio_samples)),
        )

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)


load_transcriber = TranscriberV1.load

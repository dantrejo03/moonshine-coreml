"""Version 1 in Core ML: its three packages, what goes in and out of each, and how they join into a transcriber.

    embedder_coreml: audio_samples                                 -> normalized_audio_frames   once per clip
    encoder3:        normalized_audio_frames, encoder_frame_mask   -> encoder_frames            once per clip
    decoder:         token_ids, encoder_frames, encoder_frame_mask -> logits                    once per token

    encoder4 and encoder4_cached do encoder3's work in chunks of 256 encoder frames, on four-dimensional tensors:
    encoder4:        channels_first_audio_frames, key_mask         -> encoder_frames            once per chunk
    encoder4_cached: the same and an EncoderState                  -> encoder_frames and the next EncoderState
    Their inputs and outputs are in the package's own precision, as AudioFrameReformatter.swift makes float16.
    TranscriberV1 doesn't use them yet. The app's V1CachedEncoder.swift uses encoder4_cached.

EmbedderAccelerate.swift does embedder_coreml's work with Accelerate. embedder_coreml at float32 is its reference. The
Swift files are in swift/Transcription/.

    from moonshine_coreml.coreml.models.v1 import TranscriberV1
    TranscriberV1.load("float16").transcribe(audio_samples)

The shared parts are elsewhere: converting and the operation fixes in coreml_tools/conversion.py, loading in
coreml_tools/prediction.py, generate()'s greedy loop in decoding.py. The decoder converts and runs as the baseline's,
from versions/baseline/coreml.py.
"""

from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.coreml_tools.conversion import MODELS_DIRECTORY, PRECISIONS, convert_module
from moonshine_coreml.decoding import greedy_decode
from moonshine_coreml.coreml_tools.prediction import load_package
from moonshine_coreml.reference.hugging_face_model import SAMPLES_PER_FRAME, load_tokenizer, max_token_count_for_audio
from moonshine_coreml.versions.baseline.coreml import convert_decoder, make_example_encoder_frame_mask, predict_logits
from moonshine_coreml.versions.baseline.pytorch import FIXED_AUDIO_SAMPLE_COUNT, prepare_encoder_inputs
from moonshine_coreml.pytorch.models.v1.v1 import (
    CachedChunkEncoder,
    Decoder,
    Embedder,
    Encoder,
    OverlappingChunkEncoder,
)
from moonshine_coreml.pytorch.models.v1.v1_support import (
    AUDIO_FRAMES_PER_ENCODER_FRAME,
    AUDIO_FRAME_COUNT,
    ENCODER_CHUNK_FRAME_COUNT,
    PAST_FRAMES_PER_LAYER,
    make_first_state,
)

PACKAGES_DIRECTORY = MODELS_DIRECTORY / "v1"
# Package names start with the version because the watch app bundles packages from several directories side by side.
EMBEDDER_PACKAGE_NAME = "v1_embedder_coreml"
ENCODER_PACKAGE_NAME = "v1_encoder3"
ENCODER4_PACKAGE_NAME = "v1_encoder4"
ENCODER4_CACHED_PACKAGE_NAME = "v1_encoder4_cached"
DECODER_PACKAGE_NAME = "v1_decoder"

# Encoder4's and Encoder4Cached's numbers, in and out.
ENCODER4_DTYPE_BY_PRECISION_NAME = {"float16": numpy.float16, "float32": numpy.float32}
ENCODER4_STATE_INPUT_NAMES = ["first_convolution_inputs", "second_convolution_inputs", "past_keys", "past_values"]
ENCODER4_STATE_OUTPUT_NAMES = [f"new_{input_name}" for input_name in ENCODER4_STATE_INPUT_NAMES]


def convert_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """Every V1 package, by its name."""
    return {
        EMBEDDER_PACKAGE_NAME: convert_embedder(Embedder(model), precision),
        ENCODER_PACKAGE_NAME: convert_encoder(Encoder(model), precision),
        ENCODER4_PACKAGE_NAME: convert_encoder4(OverlappingChunkEncoder(model), precision),
        ENCODER4_CACHED_PACKAGE_NAME: convert_encoder4_cached(CachedChunkEncoder(model), precision),
        # Decoder is BaselineDecoder, so it converts as that does and is called through predict_logits.
        DECODER_PACKAGE_NAME: convert_decoder(Decoder(model), precision),
    }


def convert_embedder(embedder: Embedder, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_audio_samples = torch.randn(1, FIXED_AUDIO_SAMPLE_COUNT) * 0.1
    return convert_module(
        embedder,
        example_inputs=(example_audio_samples,),
        inputs=[coremltools.TensorType("audio_samples", shape=example_audio_samples.shape, dtype=numpy.float32)],
        # Handed over in float32, as the encoder hands its frames to the decoder.
        outputs=[coremltools.TensorType("normalized_audio_frames", dtype=numpy.float32)],
        precision=precision,
    )


def convert_encoder(encoder: Encoder, precision: coremltools.precision) -> coremltools.models.MLModel:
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


def convert_encoder4(encoder: OverlappingChunkEncoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    example_inputs = make_encoder4_example_inputs(key_count=ENCODER_CHUNK_FRAME_COUNT)
    return convert_in_its_own_precision(
        encoder, example_inputs, ["channels_first_audio_frames", "key_mask"], ["encoder_frames"], precision
    )


def convert_encoder4_cached(
    encoder: CachedChunkEncoder, precision: coremltools.precision
) -> coremltools.models.MLModel:
    example_inputs = make_encoder4_example_inputs(key_count=PAST_FRAMES_PER_LAYER + ENCODER_CHUNK_FRAME_COUNT)
    return convert_in_its_own_precision(
        encoder,
        (*example_inputs, *make_first_state()),
        ["channels_first_audio_frames", "key_mask", *ENCODER4_STATE_INPUT_NAMES],
        ["encoder_frames", *ENCODER4_STATE_OUTPUT_NAMES],
        precision,
    )


def make_encoder4_example_inputs(key_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    audio_frame_count = ENCODER_CHUNK_FRAME_COUNT * AUDIO_FRAMES_PER_ENCODER_FRAME
    return torch.randn(1, SAMPLES_PER_FRAME, 1, audio_frame_count), torch.zeros(1, key_count, 1, 1)


def convert_in_its_own_precision(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    precision: coremltools.precision,
) -> coremltools.models.MLModel:
    """Inputs and outputs in the package's precision, so that float16 has no conversion at either end."""
    precision_name = next(name for name, value in PRECISIONS.items() if value == precision)
    dtype = ENCODER4_DTYPE_BY_PRECISION_NAME[precision_name]
    return convert_module(
        module,
        example_inputs=example_inputs,
        inputs=[
            coremltools.TensorType(name, shape=example_input.shape, dtype=dtype)
            for name, example_input in zip(input_names, example_inputs, strict=True)
        ],
        outputs=[coremltools.TensorType(name, dtype=dtype) for name in output_names],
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
class CoreMLEncoder4:
    """Encoder4's package, called as OverlappingChunkEncoder is, so encode_with_overlap takes either. float32 torch
    tensors in and out."""

    encoder_model: coremltools.models.MLModel
    dtype: type[numpy.floating]

    @classmethod
    def load(cls, precision_name: str) -> "CoreMLEncoder4":
        return cls(
            load_v1_package(ENCODER4_PACKAGE_NAME, precision_name), ENCODER4_DTYPE_BY_PRECISION_NAME[precision_name]
        )

    def __call__(self, channels_first_audio_frames: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        inputs = {"channels_first_audio_frames": channels_first_audio_frames, "key_mask": key_mask}
        (encoder_frames,) = predict_in_precision(self.encoder_model, inputs, ["encoder_frames"], self.dtype)
        return encoder_frames


@dataclass(frozen=True)
class CoreMLEncoder4Cached:
    """Encoder4Cached's package, called as CachedChunkEncoder is, so encode_with_cache takes either. float32 torch
    tensors in and out."""

    encoder_model: coremltools.models.MLModel
    dtype: type[numpy.floating]

    @classmethod
    def load(cls, precision_name: str) -> "CoreMLEncoder4Cached":
        return cls(
            load_v1_package(ENCODER4_CACHED_PACKAGE_NAME, precision_name),
            ENCODER4_DTYPE_BY_PRECISION_NAME[precision_name],
        )

    def __call__(
        self, channels_first_audio_frames: torch.Tensor, key_mask: torch.Tensor, *state: torch.Tensor
    ) -> list[torch.Tensor]:
        inputs = {
            "channels_first_audio_frames": channels_first_audio_frames,
            "key_mask": key_mask,
            **dict(zip(ENCODER4_STATE_INPUT_NAMES, state, strict=True)),
        }
        output_names = ["encoder_frames", *ENCODER4_STATE_OUTPUT_NAMES]
        return predict_in_precision(self.encoder_model, inputs, output_names, self.dtype)


def predict_in_precision(
    model: coremltools.models.MLModel,
    inputs: dict[str, torch.Tensor],
    output_names: list[str],
    dtype: type[numpy.floating],
) -> list[torch.Tensor]:
    prediction = model.predict({name: tensor.numpy().astype(dtype) for name, tensor in inputs.items()})
    return [torch.from_numpy(prediction[name].astype(numpy.float32)) for name in output_names]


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

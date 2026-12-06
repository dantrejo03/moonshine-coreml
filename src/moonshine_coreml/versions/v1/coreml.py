"""Version 1 in Core ML: its packages, what goes in and out of each, and how they join into transcribers.

The first section's packages, converted by convert_packages:
    embedder_coreml:          audio_samples                                 -> normalized_audio_frames   once per clip
    whole_recording_encoder:  normalized_audio_frames, encoder_frame_mask   -> encoder_frames            once per clip
    decoder:                  token_ids, encoder_frames, encoder_frame_mask -> logits                    once per token

    The chunk encoders do the whole-recording encoder's work in chunks of 256 encoder frames, on four-dimensional
    tensors:
    overlapping_chunk_encoder: channels_first_audio_frames, key_mask        -> encoder_frames            once per chunk
    cached_chunk_encoder:      the same and an EncoderState                 -> encoder_frames and the next EncoderState
    Their inputs and outputs are in the package's own precision, as AudioFrameReformatter.swift makes float16.

The second section's packages, converted by convert_stateful_packages: V1's own decoder, one token per step.
    stateful_decoder:             one token, and the encoder frames          -> logits   cross-attention cache off
    stateful_decoder_cross_cache: one token, and cross-attention keys/values -> logits   cross-attention cache on
    Both are float16 and keep the self-attention cache in Core ML state. Everything else that goes in is made once per
    clip or is a row of a table; the Swift app makes it in DecoderPreparation, CrossAttentionCache and StatefulDecoder.
    At float32 the packages are explicit_cache_decoder and explicit_cache_decoder_cross_cache: test instruments, the
    same step with the cache passed in and out. Core ML state holds only float16, and on the CPU, where float32 is
    tested, the earlier project found that the rows it writes are wrong.

The transcribers, audio in and text out:
    TranscriberV1WholeRecording     embedder, whole-recording encoder, decoder
    TranscriberV1OverlappingChunks  embedder, overlapping-chunk encoder, decoder: a difference from
                                    TranscriberV1WholeRecording is the chunking's
    TranscriberV1Stateful           embedder, cached-chunk encoder, a stateful decoder, cross-attention cache off or on:
                                    the optimized pipeline

    from moonshine_coreml.versions.v1.coreml import TranscriberV1Stateful
    TranscriberV1Stateful.load("float16", uses_cross_attention_cache=False).transcribe(audio_samples)

EmbedderAccelerate.swift does embedder_coreml's work with Accelerate. embedder_coreml at float32 is its reference. The
app's V1CachedEncoder.swift uses cached_chunk_encoder. The Swift files are in swift/Transcription/. The PyTorch
modules are in pytorch.py next to this file.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.coreml_tools.conversion import PACKAGES_ROOT_DIRECTORY, PRECISIONS, convert_module
from moonshine_coreml.coreml_tools.prediction import load_package
from moonshine_coreml.decoding import greedy_decode
from moonshine_coreml.reference.hugging_face_model import (
    SAMPLES_PER_FRAME,
    load_model_and_tokenizer,
    load_tokenizer,
    max_token_count_for_audio,
)
from moonshine_coreml.versions.v1.pytorch import (
    CachedChunkEncoder,
    Decoder,
    Embedder,
    Encoder,
    ExplicitCacheDecoder,
    OverlappingChunkEncoder,
    StatefulDecoder,
    encode_with_cache,
    encode_with_overlap,
)
from moonshine_coreml.versions.v1.pytorch_support import (
    AUDIO_FRAMES_PER_ENCODER_FRAME,
    AUDIO_FRAME_COUNT,
    CROSS_ATTENTION_CACHE_SHAPE,
    DECODER_FRAME_COUNT,
    ENCODER_CHUNK_FRAME_COUNT,
    ENCODER_FRAME_COUNT,
    FIXED_AUDIO_SAMPLE_COUNT,
    MAX_DECODER_TOKEN_COUNT,
    MAX_RECORDING_SAMPLE_COUNT,
    PAST_FRAMES_PER_LAYER,
    SELF_ATTENTION_STATE_SHAPE,
    make_cross_attention_input,
    make_first_state,
    make_rotary_tables,
    make_step_inputs,
    prepare_decoder_inputs,
    prepare_encoder_inputs,
)

# ---------------------------------------------------------------------------------------------------------------------
# Embedder, encoders and the baseline's decoder: TranscriberV1WholeRecording and TranscriberV1OverlappingChunks
# ---------------------------------------------------------------------------------------------------------------------

PACKAGES_DIRECTORY = PACKAGES_ROOT_DIRECTORY / "v1"
# Package names start with the version because the watch app bundles packages from several directories side by side.
EMBEDDER_PACKAGE_NAME = "v1_embedder_coreml"
WHOLE_RECORDING_ENCODER_PACKAGE_NAME = "v1_whole_recording_encoder"
OVERLAPPING_CHUNK_ENCODER_PACKAGE_NAME = "v1_overlapping_chunk_encoder"
CACHED_CHUNK_ENCODER_PACKAGE_NAME = "v1_cached_chunk_encoder"
DECODER_PACKAGE_NAME = "v1_decoder"

# The chunk encoders' numbers, in and out.
CHUNK_ENCODER_DTYPE_BY_PRECISION_NAME = {"float16": numpy.float16, "float32": numpy.float32}
CHUNK_ENCODER_STATE_INPUT_NAMES = ["first_convolution_inputs", "second_convolution_inputs", "past_keys", "past_values"]
CHUNK_ENCODER_STATE_OUTPUT_NAMES = [f"new_{input_name}" for input_name in CHUNK_ENCODER_STATE_INPUT_NAMES]
# Traced with several tokens so the causal mask between them is part of what gets recorded.
DECODER_TRACE_TOKEN_COUNT = 4


def convert_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """Every V1 package, by its name."""
    return {
        EMBEDDER_PACKAGE_NAME: convert_embedder(Embedder(model), precision),
        WHOLE_RECORDING_ENCODER_PACKAGE_NAME: convert_encoder(Encoder(model), precision),
        OVERLAPPING_CHUNK_ENCODER_PACKAGE_NAME: convert_overlapping_chunk_encoder(
            OverlappingChunkEncoder(model), precision
        ),
        CACHED_CHUNK_ENCODER_PACKAGE_NAME: convert_cached_chunk_encoder(CachedChunkEncoder(model), precision),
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


def make_example_encoder_frame_mask() -> torch.Tensor:
    """Half real frames, half padding: tracing records operations, not values, but this keeps the example realistic."""
    example_encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    example_encoder_frame_mask[:, : ENCODER_FRAME_COUNT // 2] = 1
    return example_encoder_frame_mask


def convert_decoder(decoder: Decoder, precision: coremltools.precision) -> coremltools.models.MLModel:
    """The baseline's decoder conversion, copied."""
    hidden_size = decoder.decoder.config.encoder_config.hidden_size
    example_token_ids = torch.ones(1, DECODER_TRACE_TOKEN_COUNT, dtype=torch.int32)
    example_encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size)
    example_encoder_frame_mask = make_example_encoder_frame_mask()
    return convert_module(
        decoder,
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


def convert_overlapping_chunk_encoder(
    encoder: OverlappingChunkEncoder, precision: coremltools.precision
) -> coremltools.models.MLModel:
    example_inputs = make_chunk_encoder_example_inputs(key_count=ENCODER_CHUNK_FRAME_COUNT)
    return convert_in_its_own_precision(
        encoder, example_inputs, ["channels_first_audio_frames", "key_mask"], ["encoder_frames"], precision
    )


def convert_cached_chunk_encoder(
    encoder: CachedChunkEncoder, precision: coremltools.precision
) -> coremltools.models.MLModel:
    example_inputs = make_chunk_encoder_example_inputs(key_count=PAST_FRAMES_PER_LAYER + ENCODER_CHUNK_FRAME_COUNT)
    return convert_in_its_own_precision(
        encoder,
        (*example_inputs, *make_first_state()),
        ["channels_first_audio_frames", "key_mask", *CHUNK_ENCODER_STATE_INPUT_NAMES],
        ["encoder_frames", *CHUNK_ENCODER_STATE_OUTPUT_NAMES],
        precision,
    )


def make_chunk_encoder_example_inputs(key_count: int) -> tuple[torch.Tensor, torch.Tensor]:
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
    dtype = CHUNK_ENCODER_DTYPE_BY_PRECISION_NAME[precision_name]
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
    return load_package(PACKAGES_DIRECTORY, package_name, precision_name, "convert.py --version v1")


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


def predict_logits(
    decoder_model: coremltools.models.MLModel,
    token_ids: numpy.ndarray,
    encoder_frames: numpy.ndarray,
    encoder_frame_mask: numpy.ndarray,
) -> numpy.ndarray:
    """The baseline's, copied. token_ids int32 [1, token_count], every token so far starting with the start token.
    Returns logits float32 [1, vocabulary_size], the scores for the next token."""
    return decoder_model.predict({
        "token_ids": token_ids.astype(numpy.int32),
        "encoder_frames": encoder_frames.astype(numpy.float32),
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["logits"]


@dataclass(frozen=True)
class CoreMLOverlappingChunkEncoder:
    """The overlapping-chunk encoder's package, called as OverlappingChunkEncoder is, so encode_with_overlap takes
    either. float32 torch tensors in and out."""

    encoder_model: coremltools.models.MLModel
    dtype: type[numpy.floating]

    @classmethod
    def load(cls, precision_name: str) -> "CoreMLOverlappingChunkEncoder":
        return cls(
            load_v1_package(OVERLAPPING_CHUNK_ENCODER_PACKAGE_NAME, precision_name),
            CHUNK_ENCODER_DTYPE_BY_PRECISION_NAME[precision_name],
        )

    def __call__(self, channels_first_audio_frames: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        inputs = {"channels_first_audio_frames": channels_first_audio_frames, "key_mask": key_mask}
        (encoder_frames,) = predict_in_precision(self.encoder_model, inputs, ["encoder_frames"], self.dtype)
        return encoder_frames


@dataclass(frozen=True)
class CoreMLCachedChunkEncoder:
    """The cached-chunk encoder's package, called as CachedChunkEncoder is, so encode_with_cache takes either.
    float32 torch tensors in and out."""

    encoder_model: coremltools.models.MLModel
    dtype: type[numpy.floating]

    @classmethod
    def load(cls, precision_name: str) -> "CoreMLCachedChunkEncoder":
        return cls(
            load_v1_package(CACHED_CHUNK_ENCODER_PACKAGE_NAME, precision_name),
            CHUNK_ENCODER_DTYPE_BY_PRECISION_NAME[precision_name],
        )

    def __call__(
        self, channels_first_audio_frames: torch.Tensor, key_mask: torch.Tensor, *state: torch.Tensor
    ) -> list[torch.Tensor]:
        inputs = {
            "channels_first_audio_frames": channels_first_audio_frames,
            "key_mask": key_mask,
            **dict(zip(CHUNK_ENCODER_STATE_INPUT_NAMES, state, strict=True)),
        }
        output_names = ["encoder_frames", *CHUNK_ENCODER_STATE_OUTPUT_NAMES]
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
class TranscriberV1WholeRecording:
    embedder_model: coremltools.models.MLModel
    encoder_model: coremltools.models.MLModel
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "TranscriberV1WholeRecording":
        return cls(
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            load_v1_package(WHOLE_RECORDING_ENCODER_PACKAGE_NAME, precision_name),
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


@dataclass(frozen=True)
class TranscriberV1OverlappingChunks:
    embedder_model: coremltools.models.MLModel
    encoder: CoreMLOverlappingChunkEncoder
    decoder_model: coremltools.models.MLModel
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str) -> "TranscriberV1OverlappingChunks":
        return cls(
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            CoreMLOverlappingChunkEncoder.load(precision_name),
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


# ---------------------------------------------------------------------------------------------------------------------
# One token per step: the stateful decoders and TranscriberV1Stateful
# ---------------------------------------------------------------------------------------------------------------------


# The longest clip the stateful decoders take; TranscriberV1WholeRecording and TranscriberV1OverlappingChunks take 35 s.
MAX_AUDIO_SAMPLE_COUNT = MAX_RECORDING_SAMPLE_COUNT
# Written by scripts/export_decoder_tables.py, for the app's Swift.
DECODER_TABLES_DIRECTORY = PACKAGES_DIRECTORY / "v1_decoder_tables"

STEP_INPUT_NAMES = ["token_id", "position", "rotary_cos", "rotary_sin", "self_attention_mask", "cross_attention_mask"]
SELF_ATTENTION_CACHE_NAMES = ["self_attention_keys", "self_attention_values"]  # StatefulDecoder's buffers
NEW_SELF_ATTENTION_CACHE_NAMES = [f"new_{name}" for name in SELF_ATTENTION_CACHE_NAMES]
INTEGER_INPUT_NAMES = ["token_id", "position"]
# The traced position: some rows are written before it, and some aren't yet.
TRACE_POSITION = 3


def cross_attention_input_names(uses_cross_attention_cache: bool) -> list[str]:
    if uses_cross_attention_cache:
        return ["cross_attention_keys", "cross_attention_values"]
    return ["positioned_encoder_frames"]


def decoder_package_name(precision_name: str, uses_cross_attention_cache: bool) -> str:
    name = {"float16": "v1_stateful_decoder", "float32": "v1_explicit_cache_decoder"}[precision_name]
    return f"{name}_cross_cache" if uses_cross_attention_cache else name


def convert_stateful_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """The decoder with the cross-attention cache off and on, by package name. The embedder and encoder are
    convert_packages'."""
    precision_name = next(name for name, value in PRECISIONS.items() if value == precision)
    convert_one_decoder = {"float16": convert_stateful_decoder, "float32": convert_explicit_cache_decoder}[
        precision_name
    ]
    return {
        decoder_package_name(precision_name, uses_cross_attention_cache): convert_one_decoder(
            model, uses_cross_attention_cache
        )
        for uses_cross_attention_cache in (False, True)
    }


def convert_stateful_decoder(
    model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool
) -> coremltools.models.MLModel:
    """float16 in, so nothing is converted on the way in; float32 logits."""
    step_inputs, cross_attention_input = make_example_inputs(model, uses_cross_attention_cache)
    input_names = [*STEP_INPUT_NAMES, *cross_attention_input_names(uses_cross_attention_cache)]
    example_inputs = (*step_inputs, *cross_attention_input)
    return convert_module(
        StatefulDecoder(model, uses_cross_attention_cache),
        example_inputs=example_inputs,
        inputs=make_input_types(input_names, example_inputs, numpy.float16),
        outputs=[coremltools.TensorType("logits", dtype=numpy.float32)],
        precision=coremltools.precision.FLOAT16,
        states=[
            coremltools.StateType(
                wrapped_type=coremltools.TensorType(shape=SELF_ATTENTION_STATE_SHAPE, dtype=numpy.float16), name=name
            )
            for name in SELF_ATTENTION_CACHE_NAMES
        ],
    )


def convert_explicit_cache_decoder(
    model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool
) -> coremltools.models.MLModel:
    step_inputs, cross_attention_input = make_example_inputs(model, uses_cross_attention_cache)
    example_cache = (torch.randn(SELF_ATTENTION_STATE_SHAPE), torch.randn(SELF_ATTENTION_STATE_SHAPE))
    input_names = [
        *STEP_INPUT_NAMES, *SELF_ATTENTION_CACHE_NAMES, *cross_attention_input_names(uses_cross_attention_cache)
    ]
    example_inputs = (*step_inputs, *example_cache, *cross_attention_input)
    return convert_module(
        ExplicitCacheDecoder(model, uses_cross_attention_cache),
        example_inputs=example_inputs,
        inputs=make_input_types(input_names, example_inputs, numpy.float32),
        outputs=[
            coremltools.TensorType(name, dtype=numpy.float32) for name in ["logits", *NEW_SELF_ATTENTION_CACHE_NAMES]
        ],
        precision=coremltools.precision.FLOAT32,
    )


def make_example_inputs(
    model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """One step's inputs, then the cross-attention input."""
    step_inputs = (*make_step_inputs(1, TRACE_POSITION, make_rotary_tables(model)), torch.zeros(1, 1, 1, DECODER_FRAME_COUNT))
    if uses_cross_attention_cache:
        return step_inputs, (torch.randn(CROSS_ATTENTION_CACHE_SHAPE), torch.randn(CROSS_ATTENTION_CACHE_SHAPE))
    hidden_size = model.model.decoder.config.hidden_size
    return step_inputs, (torch.randn(1, DECODER_FRAME_COUNT, hidden_size),)


def make_input_types(
    names: list[str], example_inputs: tuple[torch.Tensor, ...], float_dtype: type[numpy.floating]
) -> list[coremltools.TensorType]:
    return [
        coremltools.TensorType(
            name, shape=example_input.shape, dtype=numpy.int32 if name in INTEGER_INPUT_NAMES else float_dtype
        )
        for name, example_input in zip(names, example_inputs, strict=True)
    ]


# One step: (token id, position) -> logits float32 [1, vocabulary size].
ScoreNextToken = Callable[[int, int], numpy.ndarray]


@dataclass(frozen=True)
class CoreMLDecoder:
    """A decoder package. begin_clip gives a function that runs one step, so a clip's cache can't reach the next clip."""

    package: coremltools.models.MLModel
    precision_name: str
    uses_cross_attention_cache: bool
    rotary_tables: tuple[torch.Tensor, torch.Tensor]

    @classmethod
    def load(
        cls,
        model: MoonshineStreamingForConditionalGeneration,
        precision_name: str,
        uses_cross_attention_cache: bool,
    ) -> "CoreMLDecoder":
        package = load_package(
            PACKAGES_DIRECTORY,
            decoder_package_name(precision_name, uses_cross_attention_cache),
            precision_name,
            "convert.py --version v1_stateful",
        )
        return cls(package, precision_name, uses_cross_attention_cache, make_rotary_tables(model))

    def begin_clip(
        self, cross_attention_mask: torch.Tensor, cross_attention_input: tuple[torch.Tensor, ...]
    ) -> ScoreNextToken:
        names = cross_attention_input_names(self.uses_cross_attention_cache)
        clip_inputs = {
            "cross_attention_mask": cross_attention_mask.numpy(),
            **{name: tensor.numpy() for name, tensor in zip(names, cross_attention_input, strict=True)},
        }
        if self.precision_name == "float16":
            return functools.partial(self.predict_with_state, clip_inputs, self.package.make_state())
        cache = {name: numpy.zeros(SELF_ATTENTION_STATE_SHAPE, numpy.float32) for name in SELF_ATTENTION_CACHE_NAMES}
        return functools.partial(self.predict_with_explicit_cache, clip_inputs, cache)

    def predict_with_state(self, clip_inputs: dict, state, token_id: int, position: int) -> numpy.ndarray:
        return self.package.predict({**self.step_inputs(token_id, position), **clip_inputs}, state=state)["logits"]

    def predict_with_explicit_cache(self, clip_inputs: dict, cache: dict, token_id: int, position: int) -> numpy.ndarray:
        outputs = self.package.predict({**self.step_inputs(token_id, position), **clip_inputs, **cache})
        for name, new_name in zip(SELF_ATTENTION_CACHE_NAMES, NEW_SELF_ATTENTION_CACHE_NAMES, strict=True):
            cache[name] = outputs[new_name]
        return outputs["logits"]

    def step_inputs(self, token_id: int, position: int) -> dict[str, numpy.ndarray]:
        step_inputs = make_step_inputs(token_id, position, self.rotary_tables)
        return {name: tensor.numpy() for name, tensor in zip(STEP_INPUT_NAMES[:-1], step_inputs, strict=True)}


@dataclass(frozen=True)
class TranscriberV1Stateful:
    model: MoonshineStreamingForConditionalGeneration  # for what Swift does: the positions and the projections
    embedder_package: coremltools.models.MLModel
    encoder: CoreMLCachedChunkEncoder
    decoder: CoreMLDecoder
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str, uses_cross_attention_cache: bool) -> "TranscriberV1Stateful":
        model, tokenizer = load_model_and_tokenizer()
        return cls(
            model,
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            CoreMLCachedChunkEncoder.load(precision_name),
            CoreMLDecoder.load(model, precision_name, uses_cross_attention_cache),
            tokenizer,
        )

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """At most 15 s: prepare_decoder_inputs raises past that."""
        audio_input, encoder_frame_mask = (tensor.numpy() for tensor in prepare_encoder_inputs(audio_samples))
        normalized_audio_frames = predict_normalized_audio_frames(self.embedder_package, audio_input)
        channels_first_audio_frames = torch.from_numpy(normalized_audio_frames).transpose(1, 2).unsqueeze(2)
        real_frames = encode_with_cache(self.encoder, channels_first_audio_frames, int(encoder_frame_mask.sum()))
        with torch.no_grad():
            prepared = prepare_decoder_inputs(self.model, real_frames[:, :, 0].transpose(1, 2))
            cross_attention_input = make_cross_attention_input(
                self.model, prepared, self.decoder.uses_cross_attention_cache
            )
        score_next_token = self.decoder.begin_clip(prepared.cross_attention_mask, cross_attention_input)
        return greedy_decode(
            lambda token_ids: score_next_token(int(token_ids[0, -1]), token_ids.shape[1] - 1),
            max_token_count_for_audio(len(audio_samples)),
        )

    def transcribe(self, audio_samples: numpy.ndarray) -> str:
        return self.tokenizer.decode(self.transcribe_token_ids(audio_samples), skip_special_tokens=True)

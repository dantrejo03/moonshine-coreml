"""V1 with its own decoder (pytorch/models/v1_decoder.py): its packages, and how they join into a transcriber.

    stateful_decoder:             one token, and the encoder frames          -> logits   cross-attention cache off
    stateful_decoder_cross_cache: one token, and cross-attention keys/values -> logits   cross-attention cache on

Both are float16 and keep the self-attention cache in Core ML state. Everything else that goes in is made once per clip or
is a row of a table; the Swift app makes it in DecoderPreparation, CrossAttentionCache and StatefulDecoder.

At float32 the packages are explicit_cache_decoder and explicit_cache_decoder_cross_cache: test instruments, the same
step with the cache passed in and out. Core ML state holds only float16, and on the CPU, where float32 is tested, the
earlier project found that the rows it writes are wrong.

This file is the version with the cross-attention cache off; v1_stateful_cross_cache.py turns it on.

    from moonshine_coreml.coreml.models.v1_stateful import TranscriberV1Stateful
    TranscriberV1Stateful.load("float16", uses_cross_attention_cache=True).transcribe(audio_samples)

The embedder and encoder packages are V1's (coreml/models/v1.py).
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

import coremltools
import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.coreml.conversion import PRECISIONS, convert_module
from moonshine_coreml.coreml.models.v1 import (
    EMBEDDER_PACKAGE_NAME,
    PACKAGES_DIRECTORY,
    CoreMLEncoder4Cached,
    load_v1_package,
    predict_normalized_audio_frames,
)
from moonshine_coreml.coreml.pipeline import greedy_decode
from moonshine_coreml.coreml.prediction import load_package
from moonshine_coreml.hugging_face_model import load_model_and_tokenizer, max_token_count_for_audio
from moonshine_coreml.pytorch.models.baseline import prepare_encoder_inputs
from moonshine_coreml.pytorch.models.v1 import encode_with_cache
from moonshine_coreml.pytorch.models.v1_decoder import (
    CROSS_ATTENTION_CACHE_SHAPE,
    DECODER_FRAME_COUNT,
    MAX_RECORDING_SAMPLE_COUNT,
    SELF_ATTENTION_STATE_SHAPE,
    ExplicitCacheDecoder_V1,
    StatefulDecoder_V1,
    make_cross_attention_input,
    make_rotary_tables,
    make_step_inputs,
    prepare_decoder_inputs,
)

MAX_AUDIO_SAMPLE_COUNT = MAX_RECORDING_SAMPLE_COUNT
# Written by scripts/models/export_decoder_tables.py, for the app's Swift.
DECODER_TABLES_DIRECTORY = PACKAGES_DIRECTORY / "v1_decoder_tables"

STEP_INPUT_NAMES = ["token_id", "position", "rotary_cos", "rotary_sin", "self_attention_mask", "cross_attention_mask"]
SELF_ATTENTION_CACHE_NAMES = ["self_attention_keys", "self_attention_values"]  # StatefulDecoder_V1's buffers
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


def convert_packages(
    model: MoonshineStreamingForConditionalGeneration, precision: coremltools.precision
) -> dict[str, coremltools.models.MLModel]:
    """The decoder with the cross-attention cache off and on, by package name. The embedder and encoder are V1's."""
    precision_name = next(name for name, value in PRECISIONS.items() if value == precision)
    convert_decoder = {"float16": convert_stateful_decoder, "float32": convert_explicit_cache_decoder}[precision_name]
    return {
        decoder_package_name(precision_name, uses_cross_attention_cache): convert_decoder(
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
        StatefulDecoder_V1(model, uses_cross_attention_cache),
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
        ExplicitCacheDecoder_V1(model, uses_cross_attention_cache),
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
            "models/convert_model.py --model v1_stateful",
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
    encoder: CoreMLEncoder4Cached
    decoder: CoreMLDecoder
    tokenizer: AutoTokenizer

    @classmethod
    def load(cls, precision_name: str, uses_cross_attention_cache: bool) -> "TranscriberV1Stateful":
        model, tokenizer = load_model_and_tokenizer()
        return cls(
            model,
            load_v1_package(EMBEDDER_PACKAGE_NAME, precision_name),
            CoreMLEncoder4Cached.load(precision_name),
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


load_transcriber = functools.partial(TranscriberV1Stateful.load, uses_cross_attention_cache=False)

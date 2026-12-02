"""Decoder lab: timing experiments on the V1 stateful decoder, all in one Core ML package, measured in one watch run.

Each experiment is a variant of the decoder with the same weights: parts removed, fewer layers, fewer audio frames, or
another way of computing the same thing. Each becomes one function of a multi-function package, whose functions store
shared weights once, so all the variants take the real decoder's 46 MB. The V1DecoderLab scheme's app runs every
function the same way (DecoderLabRunner.swift): fixed inputs, a fixed number of steps, interleaved rounds with a pause
between functions, and research/decoder_lab_trace.py turns one Instruments trace of it into a table per function.

    .venv/bin/python research/decoder_lab.py

Writes packages/v1/v1_decoder_lab_float16.mlpackage. Variants marked computes_same_scores_as_real are candidates for a
real conversion change, so this first checks in PyTorch that they give the real decoder's scores on a few steps. The
others are diagnostics whose output is wrong; a step's Neural Engine time doesn't depend on its values.

The runner and the analysis order the functions the same way: "real" first, then the rest alphabetically.
"""

import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import coremltools
import numpy
import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from moonshine_coreml.coreml_tools.conversion import convert_module, package_path, package_size_megabytes
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.versions.v1 import coreml as v1_coreml
from moonshine_coreml.versions.v1.pytorch import StatefulDecoder
from moonshine_coreml.versions.v1.pytorch_support import (
    DECODER_FRAME_COUNT,
    DISALLOWED_SCORE,
    HEAD_COUNT,
    HEAD_DIM,
    LAYER_COUNT,
    PADDED_ROW_WIDTH,
    DecoderStep,
    attend,
    attend_to_cached_encoder_frames,
    make_rotary_tables,
    make_step_inputs,
    project_to_cross_attention_keys_and_values,
    project_to_heads,
    rotate,
    split_into_heads,
)

LAB_PACKAGE_NAME = "v1_decoder_lab"


@dataclass(frozen=True)
class LabVariant:
    function_name: str
    kept_layer_count: int = LAYER_COUNT
    # "self_attention", "cross_attention" or "feed_forward": left out of every layer.
    removed_part: str | None = None
    # How many encoder frames the function takes as input: fewer than 750 is a bucket for shorter clips.
    input_frame_count: int = DECODER_FRAME_COUNT
    # How many of its input frames cross-attention uses; fewer than the input are cut off inside the model.
    attended_frame_count: int = DECODER_FRAME_COUNT
    # "heads": as shipped. "without_head_transpose": keys and values stay [frames, 320] and one query attends with
    # multiply-and-sum, no transpose into heads. "padded_to_64": queries, keys and values padded from 40 to 64 wide.
    cross_attention_form: str = "heads"
    # False: each layer attends only to the new token's own key and value, with no state write or read.
    self_attention_uses_state: bool = True
    # False: returns the final normalization's 320 values instead of scoring all 32,768 words.
    scores_words: bool = True
    # True: takes the token's 320 values (its row of the table, looked up in Swift) as "token_embedding" instead of
    # token_id, so the program has no CPU lookup in front of the Neural Engine.
    takes_token_embedding: bool = False
    # True: the output stays float16, so the program has no cast to float32 on the CPU at the end.
    returns_float16: bool = False
    # Checked in PyTorch before converting: the same scores as the real decoder, scoring the 320 values with the table
    # where the variant doesn't score words itself.
    computes_same_scores_as_real: bool = False

    @property
    def uses_state(self) -> bool:
        return self.removed_part != "self_attention" and self.self_attention_uses_state


VARIANTS = [
    LabVariant("real", computes_same_scores_as_real=True),
    LabVariant("one_layer", kept_layer_count=1),
    LabVariant("three_layers", kept_layer_count=3),
    LabVariant("without_self_attention", removed_part="self_attention"),
    LabVariant("without_cross_attention", removed_part="cross_attention"),
    LabVariant("without_feed_forward", removed_part="feed_forward"),
    LabVariant("attending_250_frames", attended_frame_count=250),
    LabVariant("attending_500_frames", attended_frame_count=500),
    # Buckets: the decoder for clips up to 5 s and 10 s, taking only that many frames, so nothing is cut on the CPU.
    LabVariant(
        "bucket_250_frames", input_frame_count=250, attended_frame_count=250, computes_same_scores_as_real=True
    ),
    LabVariant(
        "bucket_500_frames", input_frame_count=500, attended_frame_count=500, computes_same_scores_as_real=True
    ),
    LabVariant(
        "cross_attention_without_head_transpose",
        cross_attention_form="without_head_transpose",
        computes_same_scores_as_real=True,
    ),
    LabVariant("cross_attention_padded_to_64", cross_attention_form="padded_to_64", computes_same_scores_as_real=True),
    LabVariant("self_attention_without_state", self_attention_uses_state=False),
    LabVariant("without_word_scoring", scores_words=False),
    LabVariant("token_embedding_input", takes_token_embedding=True, computes_same_scores_as_real=True),
    # The whole proposal: lookup and scoring in Swift, one Neural Engine segment.
    LabVariant(
        "token_embedding_input_without_word_scoring",
        takes_token_embedding=True,
        scores_words=False,
        returns_float16=True,
        computes_same_scores_as_real=True,
    ),
]


def attend_without_head_transpose(
    attention: nn.Module, hidden_states: torch.Tensor, frames: torch.Tensor, cross_attention_mask: torch.Tensor
) -> torch.Tensor:
    """Cross-attention for one token with keys and values left as [1, frames, 320]: each head's scores are the products
    with the query summed over its 40 channels, so heads are split along the last axis and nothing is transposed.
    hidden_states [1, 1, 320], frames [1, frame_count, 320], mask [1, 1, 1, frame_count]. Returns [1, 1, 320]."""
    frame_count = frames.shape[1]
    queries = attention.q_proj(hidden_states) * attention.scaling
    keys = attention.k_proj(frames)
    values = attention.v_proj(frames)
    scores = (keys * queries).reshape(1, frame_count, HEAD_COUNT, HEAD_DIM).sum(dim=-1)
    weights = (scores + cross_attention_mask.reshape(1, frame_count, 1)).softmax(dim=1)
    heads = (values.reshape(1, frame_count, HEAD_COUNT, HEAD_DIM) * weights.unsqueeze(-1)).sum(dim=1)
    return attention.o_proj(heads.reshape(1, 1, HEAD_COUNT * HEAD_DIM))


def attend_padded_to_64(
    attention: nn.Module, hidden_states: torch.Tensor, frames: torch.Tensor, cross_attention_mask: torch.Tensor
) -> torch.Tensor:
    """Cross-attention as shipped, with queries, keys and values padded with zeros from 40 to 64 wide before attending,
    the self-attention state's row width. The zeros add nothing to the scores, and the padded outputs are dropped."""
    keys, values = project_to_cross_attention_keys_and_values(attention, frames)
    padding = (0, PADDED_ROW_WIDTH - HEAD_DIM)
    queries = functional.pad(split_into_heads(attention, attention.q_proj(hidden_states)), padding)
    output, _ = sdpa_attention_forward(
        attention,
        queries,
        functional.pad(keys, padding),
        functional.pad(values, padding),
        cross_attention_mask,
        dropout=0.0,
        scaling=attention.scaling,
        is_causal=False,
    )
    return attention.o_proj(output[..., :HEAD_DIM].reshape(1, 1, HEAD_COUNT * HEAD_DIM).contiguous())


class LabDecoderStep(DecoderStep):
    """DecoderStep.forward copied, with a variant's changes. Copied rather than changed there, so the shipping decoder
    stays as it is."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration, variant: LabVariant):
        super().__init__(model, uses_cross_attention_cache=False)
        self.variant = variant
        self.layers = nn.ModuleList(list(self.layers)[: variant.kept_layer_count])

    def forward(
        self,
        token_id,
        rotary_cos,
        rotary_sin,
        self_attention_mask,
        cross_attention_mask,
        cross_attention_input,
        write_and_read_layer_cache,
    ) -> torch.Tensor:
        variant = self.variant
        (frames,) = cross_attention_input
        # With takes_token_embedding the first input is already the token's row of the table.
        hidden_states = token_id if variant.takes_token_embedding else self.embed_tokens(token_id)
        if not variant.uses_state:
            # coremltools rejects a state nothing uses, so write one zero row into layer 0's keys and values: two writes
            # of 8 x 64 values, next to nothing beside a layer's ~1 ms.
            zero_row = hidden_states.new_zeros((1, HEAD_COUNT, 1, HEAD_DIM))
            write_and_read_layer_cache(0, zero_row, zero_row)
        for layer_index, layer in enumerate(self.layers):
            if variant.removed_part != "self_attention":
                normalized_states = layer.input_layernorm(hidden_states)
                self_attention = layer.self_attn
                queries = rotate(
                    project_to_heads(self_attention, self_attention.q_proj, normalized_states), rotary_cos, rotary_sin
                )
                new_keys = rotate(
                    project_to_heads(self_attention, self_attention.k_proj, normalized_states), rotary_cos, rotary_sin
                )
                new_values = project_to_heads(self_attention, self_attention.v_proj, normalized_states)
                if variant.self_attention_uses_state:
                    keys, values = write_and_read_layer_cache(layer_index, new_keys, new_values)
                    hidden_states = hidden_states + attend(self_attention, queries, keys, values, self_attention_mask)
                else:
                    hidden_states = hidden_states + attend(self_attention, queries, new_keys, new_values, None)

            if variant.removed_part != "cross_attention":
                cross_attention = layer.encoder_attn
                normalized_states = layer.post_attention_layernorm(hidden_states)
                if variant.cross_attention_form == "heads":
                    keys, values = project_to_cross_attention_keys_and_values(cross_attention, frames)
                    attended = attend_to_cached_encoder_frames(
                        cross_attention, normalized_states, keys, values, cross_attention_mask
                    )
                elif variant.cross_attention_form == "without_head_transpose":
                    attended = attend_without_head_transpose(
                        cross_attention, normalized_states, frames, cross_attention_mask
                    )
                elif variant.cross_attention_form == "padded_to_64":
                    attended = attend_padded_to_64(cross_attention, normalized_states, frames, cross_attention_mask)
                else:
                    raise ValueError(f"unknown cross-attention form {variant.cross_attention_form!r}")
                hidden_states = hidden_states + attended

            if variant.removed_part != "feed_forward":
                hidden_states = hidden_states + layer.mlp(layer.final_layernorm(hidden_states))
        final_states = self.final_norm(hidden_states)[:, -1]
        if not variant.scores_words:
            return final_states
        return functional.linear(final_states, self.embed_tokens.weight)


class LabStatefulDecoder(StatefulDecoder):
    """StatefulDecoder with LabDecoderStep, which first cuts the frames and the cross-attention mask to the variant's
    attended count when it is below its input count. A subclass, not a wrapper, so the state buffers keep the names
    coremltools finds them by."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration, variant: LabVariant):
        super().__init__(model, uses_cross_attention_cache=False)
        self.step = LabDecoderStep(model, variant)
        self.input_frame_count = variant.input_frame_count
        self.attended_frame_count = variant.attended_frame_count

    def forward(
        self, token_id, position, rotary_cos, rotary_sin, self_attention_mask, cross_attention_mask, frames
    ) -> torch.Tensor:
        frame_count = self.attended_frame_count
        if frame_count < self.input_frame_count:
            cross_attention_mask = cross_attention_mask[:, :, :, :frame_count]
            frames = frames[:, :frame_count, :]
        return super().forward(
            token_id, position, rotary_cos, rotary_sin, self_attention_mask, cross_attention_mask, frames
        )


def raise_unless_same_scores_as_real(model: MoonshineStreamingForConditionalGeneration, variant: LabVariant) -> None:
    """Five steps of the real decoder and the variant on the same random frames, 200 of them real (a 4 s clip, which
    fits every bucket), in float32. A bucket gets just its first frames, as Swift would give it. A variant that takes
    the token's row gets it from the table, as Swift would; one that returns the 320 values has them scored with the
    table, as Swift would."""
    generator = torch.Generator().manual_seed(0)
    frames = torch.randn(1, DECODER_FRAME_COUNT, 320, generator=generator)
    cross_attention_mask = torch.zeros(1, 1, 1, DECODER_FRAME_COUNT)
    cross_attention_mask[..., 200:] = DISALLOWED_SCORE
    variant_frames = frames[:, : variant.input_frame_count]
    variant_cross_attention_mask = cross_attention_mask[..., : variant.input_frame_count]
    token_ids = [1, 450, 3681, 29892, 278]
    rotary_tables = make_rotary_tables(model)
    table = model.model.decoder.embed_tokens.weight.detach()
    real_decoder = StatefulDecoder(model, uses_cross_attention_cache=False).eval()
    variant_decoder = LabStatefulDecoder(model, variant).eval()
    real_scores, variant_scores = [], []
    with torch.no_grad():
        for position, token_id in enumerate(token_ids):
            step_inputs = make_step_inputs(token_id, position, rotary_tables)
            real_scores.append(real_decoder(*step_inputs, cross_attention_mask, frames))
            if variant.takes_token_embedding:
                step_inputs = (table[token_id].reshape(1, 1, -1), *step_inputs[1:])
            output = variant_decoder(*step_inputs, variant_cross_attention_mask, variant_frames)
            variant_scores.append(output if variant.scores_words else functional.linear(output, table))
    largest_difference = max(float((real - other).abs().max()) for real, other in zip(real_scores, variant_scores))
    if largest_difference > 1e-3:
        raise ValueError(f"{variant.function_name} differs from the real decoder by {largest_difference} in float32")
    print(f"  {variant.function_name}: same scores as the real decoder over 5 steps (largest difference {largest_difference:.1e})")


def convert_variant(model: MoonshineStreamingForConditionalGeneration, variant: LabVariant) -> coremltools.models.MLModel:
    """v1_coreml.convert_stateful_decoder with the cross-attention cache off, for LabStatefulDecoder."""
    step_inputs, cross_attention_input = v1_coreml.make_example_inputs(model, uses_cross_attention_cache=False)
    input_names = [*v1_coreml.STEP_INPUT_NAMES, *v1_coreml.cross_attention_input_names(uses_cross_attention_cache=False)]
    if variant.takes_token_embedding:
        input_names[input_names.index("token_id")] = "token_embedding"
        step_inputs = (torch.randn(1, 1, 320), *step_inputs[1:])
    # The cross-attention mask is the last step input, then the frames: a bucket takes only its first frames.
    frame_count = variant.input_frame_count
    step_inputs = (*step_inputs[:-1], step_inputs[-1][..., :frame_count])
    cross_attention_input = tuple(frames[:, :frame_count] for frames in cross_attention_input)
    example_inputs = (*step_inputs, *cross_attention_input)
    output_name = "logits" if variant.scores_words else "hidden_states"
    return convert_module(
        LabStatefulDecoder(model, variant),
        example_inputs=example_inputs,
        inputs=v1_coreml.make_input_types(input_names, example_inputs, numpy.float16),
        outputs=[coremltools.TensorType(output_name, dtype=numpy.float16 if variant.returns_float16 else numpy.float32)],
        precision=coremltools.precision.FLOAT16,
        states=[
            coremltools.StateType(
                wrapped_type=coremltools.TensorType(shape=v1_coreml.SELF_ATTENTION_STATE_SHAPE, dtype=numpy.float16),
                name=name,
            )
            for name in v1_coreml.SELF_ATTENTION_CACHE_NAMES
        ],
    )


def main() -> None:
    model, _ = load_model_and_tokenizer()
    print("checking the variants meant to compute the same scores as the real decoder:")
    for variant in VARIANTS:
        if variant.computes_same_scores_as_real:
            raise_unless_same_scores_as_real(model, variant)

    lab_path = package_path(v1_coreml.PACKAGES_DIRECTORY, LAB_PACKAGE_NAME, "float16")
    descriptor = coremltools.utils.MultiFunctionDescriptor()
    with tempfile.TemporaryDirectory() as temporary_directory:
        for variant in VARIANTS:
            start_time = time.perf_counter()
            single_function_path = Path(temporary_directory) / f"{variant.function_name}.mlpackage"
            convert_variant(model, variant).save(str(single_function_path))
            descriptor.add_function(
                str(single_function_path), src_function_name="main", target_function_name=variant.function_name
            )
            print(f"converted {variant.function_name} in {time.perf_counter() - start_time:.0f} s")
        descriptor.default_function_name = "real"
        if lab_path.exists():
            shutil.rmtree(lab_path)
        coremltools.utils.save_multifunction(descriptor, str(lab_path))
    print(f"{lab_path.name}: {len(VARIANTS)} functions, {package_size_megabytes(lab_path):.2f} MB")


if __name__ == "__main__":
    main()

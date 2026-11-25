"""V1's own decoder: one token per call, with the self-attention cache in the module's state.

What is done where, so that nothing is computed more often than it changes:

  once per clip, outside:  prepare_decoder_inputs adds the audio positions to the encoder frames and makes the mask that
                           hides the padding. With the cross-attention cache on, make_cross_attention_cache too.
  every step, outside:     the token's rotary cos and sin (a row of make_rotary_tables), and the mask of the cache rows
                           that hold a token. The highest score is the next token.
  every step, in here:     the token's embedding, the 6 layers and the scores.

The cross-attention cache is one flag, uses_cross_attention_cache. It moves one piece,
project_to_cross_attention_keys_and_values, from inside the step to before the loop. Nothing else differs.

    from moonshine_coreml.pytorch.models.v1_decoder import (
        StatefulDecoder_V1, make_cross_attention_input, make_rotary_tables, prepare_decoder_inputs, run_decoder_steps,
    )
    decoder = StatefulDecoder_V1(model, uses_cross_attention_cache=True)
    prepared = prepare_decoder_inputs(model, encoder_frames)       # [1, real frame count, 320]
    cross_attention_input = make_cross_attention_input(model, prepared, uses_cross_attention_cache=True)
    logits_per_step = run_decoder_steps(
        decoder, token_ids, make_rotary_tables(model), prepared.cross_attention_mask, cross_attention_input
    )

The shapes and the way the state is written are the earlier project's (~/moonshine-coreml-conversion, step5_decoder),
which ran on the Series 9's Neural Engine: rows padded from 40 numbers to 64, one slice written per layer.
"""

from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import (
    MoonshineStreamingAttention,
    rotate_half,
)

from moonshine_coreml.hugging_face_model import SAMPLE_RATE, max_token_count_for_audio
from moonshine_coreml.pytorch.cross_attention_cache import (
    PADDED_CROSS_ATTENTION_ROW_WIDTH,
    attend_to_cached_encoder_frames,
    raise_if_head_dim_is_padded,
    split_into_heads,
)
from moonshine_coreml.pytorch.models.baseline import count_real_encoder_frames

# Added to an attention score that isn't allowed. Scores reach 675 on speech, and two of these still fit in float16.
DISALLOWED_SCORE = -1e4

# The longest recording, and the encoder frames it makes: 750. Every clip is padded to this many.
MAX_RECORDING_SECONDS = 15
MAX_RECORDING_SAMPLE_COUNT = MAX_RECORDING_SECONDS * SAMPLE_RATE
DECODER_FRAME_COUNT = count_real_encoder_frames(MAX_RECORDING_SAMPLE_COUNT)

# The longest transcript, start token included, is 97. Its last token is never fed back, so there are at most 96 steps,
# and the self-attention cache has one row for each.
DECODER_STEP_COUNT = max_token_count_for_audio(MAX_RECORDING_SAMPLE_COUNT) - 1

LAYER_COUNT = 6
HEAD_COUNT = 8
HEAD_DIM = 40
# A row's 40 numbers, then zeros that are never read. With 40, the Neural Engine fails every prediction that uses the
# state, and Core ML lays the cross-attention rows out again on every call (the earlier project's findings).
PADDED_ROW_WIDTH = PADDED_CROSS_ATTENTION_ROW_WIDTH
SELF_ATTENTION_STATE_SHAPE = (LAYER_COUNT, HEAD_COUNT, DECODER_STEP_COUNT, PADDED_ROW_WIDTH)
CROSS_ATTENTION_CACHE_SHAPE = (LAYER_COUNT, HEAD_COUNT, DECODER_FRAME_COUNT, PADDED_ROW_WIDTH)


class PreparedDecoderInputs(NamedTuple):
    """Once per clip. DecoderPreparation.swift makes the same."""

    positioned_encoder_frames: torch.Tensor  # [1, DECODER_FRAME_COUNT, 320], zeros after the clip
    cross_attention_mask: torch.Tensor  # [1, 1, 1, DECODER_FRAME_COUNT], 0 for the clip's frames, then DISALLOWED_SCORE


def prepare_decoder_inputs(
    model: MoonshineStreamingForConditionalGeneration, encoder_frames: torch.Tensor
) -> PreparedDecoderInputs:
    """encoder_frames: float32 [1, real frame count, 320], the clip's frames and no padding."""
    real_frame_count = encoder_frames.shape[1]
    if not 1 <= real_frame_count <= DECODER_FRAME_COUNT:
        raise ValueError(f"{real_frame_count} encoder frames; the decoder takes 1 to {DECODER_FRAME_COUNT} (15 s)")
    positioned_frames = encoder_frames + model.model.decoder.pos_emb.weight[:real_frame_count].detach()
    padding_count = DECODER_FRAME_COUNT - real_frame_count
    cross_attention_mask = torch.zeros(1, 1, 1, DECODER_FRAME_COUNT)
    cross_attention_mask[..., real_frame_count:] = DISALLOWED_SCORE
    return PreparedDecoderInputs(functional.pad(positioned_frames, (0, 0, 0, padding_count)), cross_attention_mask)


def project_to_cross_attention_keys_and_values(
    cross_attention: MoonshineStreamingAttention, positioned_encoder_frames: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The piece the cross-attention cache moves: one layer's keys and values for the frames. [1, frames, 320] in, two of
    [1, HEAD_COUNT, frames, HEAD_DIM] out."""
    return (
        split_into_heads(cross_attention, cross_attention.k_proj(positioned_encoder_frames)),
        split_into_heads(cross_attention, cross_attention.v_proj(positioned_encoder_frames)),
    )


def make_cross_attention_cache(
    model: MoonshineStreamingForConditionalGeneration, positioned_encoder_frames: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every layer's keys and values, each CROSS_ATTENTION_CACHE_SHAPE. CrossAttentionCache.swift makes the same."""
    keys_and_values_per_layer = [
        project_to_cross_attention_keys_and_values(layer.encoder_attn, positioned_encoder_frames)
        for layer in model.model.decoder.layers
    ]
    keys, values = (torch.cat(per_layer) for per_layer in zip(*keys_and_values_per_layer, strict=True))
    padding_width = PADDED_ROW_WIDTH - HEAD_DIM
    return functional.pad(keys, (0, padding_width)), functional.pad(values, (0, padding_width))


def make_cross_attention_input(
    model: MoonshineStreamingForConditionalGeneration, prepared: PreparedDecoderInputs, uses_cross_attention_cache: bool
) -> tuple[torch.Tensor, ...]:
    """The decoder's last inputs, which are all that the flag changes: the keys and values, or the frames."""
    if uses_cross_attention_cache:
        return make_cross_attention_cache(model, prepared.positioned_encoder_frames)
    return (prepared.positioned_encoder_frames,)


def make_rotary_tables(model: MoonshineStreamingForConditionalGeneration) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin for every position, [DECODER_STEP_COUNT, HEAD_DIM] each, laid out for rotate().

    HF's rotary_emb gives 16 frequencies, written twice. apply_rotary_pos_emb keeps the first 16, repeats each in place,
    rotates each head's first 32 numbers with them and passes the last 8 through. Here those 8 have cos 1 and sin 0.
    """
    every_position = torch.arange(DECODER_STEP_COUNT)[None, :]
    with torch.no_grad():
        rotary_cos, rotary_sin = model.model.decoder.rotary_emb(torch.zeros(1), position_ids=every_position)
    rotated_count = rotary_cos.shape[-1]

    def lay_out(values_per_position: torch.Tensor, value_when_not_rotated: float) -> torch.Tensor:
        rotated = values_per_position[0, :, : rotated_count // 2].repeat_interleave(2, dim=-1)
        not_rotated = torch.full((DECODER_STEP_COUNT, HEAD_DIM - rotated_count), value_when_not_rotated)
        return torch.cat([rotated, not_rotated], dim=-1)

    return lay_out(rotary_cos, 1.0), lay_out(rotary_sin, 0.0)


def make_self_attention_mask(position: int) -> torch.Tensor:
    """[1, 1, 1, DECODER_STEP_COUNT]: 0 for the rows a token at this position may look at, its own included."""
    self_attention_mask = torch.full((1, 1, 1, DECODER_STEP_COUNT), DISALLOWED_SCORE)
    self_attention_mask[..., : position + 1] = 0.0
    return self_attention_mask


# Puts one layer's new key and value row into its cache, and gives the whole cache back: (layer index, keys
# [1, HEAD_COUNT, 1, HEAD_DIM], values) -> keys and values, [1, HEAD_COUNT, DECODER_STEP_COUNT, HEAD_DIM] each.
WriteAndReadLayerCache = Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class DecoderStep(nn.Module):
    """One step, without saying where the self-attention cache is kept. StatefulDecoder_V1 keeps it in state; for the
    float32 tests, ExplicitCacheDecoder is given it. HF's layer loop, with both attentions written out."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool):
        super().__init__()
        decoder = model.model.decoder
        raise_if_head_dim_is_padded(decoder)
        raise_if_shapes_differ(decoder.layers)
        if not torch.equal(model.proj_out.weight, decoder.embed_tokens.weight):
            raise ValueError("proj_out and embed_tokens differ, so they can't share one weight")
        self.uses_cross_attention_cache = uses_cross_attention_cache
        self.embed_tokens = decoder.embed_tokens
        self.layers = decoder.layers
        self.final_norm = decoder.norm

    def forward(
        self,
        token_id: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        cross_attention_input: tuple[torch.Tensor, ...],
        write_and_read_layer_cache: WriteAndReadLayerCache,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(token_id)
        for layer_index, layer in enumerate(self.layers):
            normalized_states = layer.input_layernorm(hidden_states)
            self_attention = layer.self_attn
            queries = rotate(project_to_heads(self_attention, self_attention.q_proj, normalized_states), rotary_cos, rotary_sin)
            new_keys = rotate(project_to_heads(self_attention, self_attention.k_proj, normalized_states), rotary_cos, rotary_sin)
            new_values = project_to_heads(self_attention, self_attention.v_proj, normalized_states)
            keys, values = write_and_read_layer_cache(layer_index, new_keys, new_values)
            hidden_states = hidden_states + attend(self_attention, queries, keys, values, self_attention_mask)

            cross_attention_keys, cross_attention_values = self.layer_cross_attention(layer_index, cross_attention_input)
            hidden_states = hidden_states + attend_to_cached_encoder_frames(
                layer.encoder_attn,
                layer.post_attention_layernorm(hidden_states),
                cross_attention_keys,
                cross_attention_values,
                cross_attention_mask,
            )
            hidden_states = hidden_states + layer.mlp(layer.final_layernorm(hidden_states))
        return functional.linear(self.final_norm(hidden_states)[:, -1], self.embed_tokens.weight)

    def layer_cross_attention(
        self, layer_index: int, cross_attention_input: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the flag takes effect."""
        if self.uses_cross_attention_cache:
            all_keys, all_values = cross_attention_input
            return (
                all_keys[layer_index : layer_index + 1, :, :, :HEAD_DIM],
                all_values[layer_index : layer_index + 1, :, :, :HEAD_DIM],
            )
        (positioned_encoder_frames,) = cross_attention_input
        return project_to_cross_attention_keys_and_values(
            self.layers[layer_index].encoder_attn, positioned_encoder_frames
        )


class StatefulDecoder_V1(nn.Module):
    """The decoder the watch runs. The self-attention cache is two buffers, which conversion turns into Core ML state, so
    it is never handed over. It isn't emptied between clips: a step reads only rows written since its own clip began."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool):
        super().__init__()
        self.step = DecoderStep(model, uses_cross_attention_cache)
        # coremltools finds each state by its buffer's name.
        self.register_buffer("self_attention_keys", torch.zeros(SELF_ATTENTION_STATE_SHAPE))
        self.register_buffer("self_attention_values", torch.zeros(SELF_ATTENTION_STATE_SHAPE))

    def forward(
        self,
        token_id: torch.Tensor,
        position: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        *cross_attention_input: torch.Tensor,
    ) -> torch.Tensor:
        """
        token_id:              int32   [1, 1], the newest token (the start token at position 0).
        position:              int32   [1], its place in the transcript, and the cache row its key and value go in.
        rotary_cos, rotary_sin: float  [1, HEAD_DIM], that position's rows of make_rotary_tables.
        self_attention_mask:   float   [1, 1, 1, DECODER_STEP_COUNT], from make_self_attention_mask.
        cross_attention_mask:  float   [1, 1, 1, DECODER_FRAME_COUNT], from prepare_decoder_inputs.
        cross_attention_input: from make_cross_attention_input: the keys and values, CROSS_ATTENTION_CACHE_SHAPE each, or
                               the frames, [1, DECODER_FRAME_COUNT, 320].
        Returns logits:        float32 [1, vocabulary size], scores for the next token.
        """

        def write_and_read(layer_index: int, keys: torch.Tensor, values: torch.Tensor):
            return (
                write_row_and_read_layer(self.self_attention_keys, layer_index, keys, position),
                write_row_and_read_layer(self.self_attention_values, layer_index, values, position),
            )

        return self.step(
            token_id, rotary_cos, rotary_sin, self_attention_mask, cross_attention_mask, cross_attention_input, write_and_read
        )


class ExplicitCacheDecoder(nn.Module):
    """A test instrument: StatefulDecoder_V1 with the cache passed in and out. Core ML state holds only float16, so this
    is what is converted at float32 to check the conversion."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration, uses_cross_attention_cache: bool):
        super().__init__()
        self.step = DecoderStep(model, uses_cross_attention_cache)

    def forward(
        self,
        token_id: torch.Tensor,
        position: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        self_attention_keys: torch.Tensor,
        self_attention_values: torch.Tensor,
        *cross_attention_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """StatefulDecoder_V1's arguments, and the cache, SELF_ATTENTION_STATE_SHAPE each. Returns logits, and the cache
        with this token's rows in it."""
        all_keys, all_values = self_attention_keys.clone(), self_attention_values.clone()

        def write_and_read(layer_index: int, keys: torch.Tensor, values: torch.Tensor):
            return (
                write_row_and_read_layer(all_keys, layer_index, keys, position),
                write_row_and_read_layer(all_values, layer_index, values, position),
            )

        logits = self.step(
            token_id, rotary_cos, rotary_sin, self_attention_mask, cross_attention_mask, cross_attention_input, write_and_read
        )
        return logits, all_keys, all_values


# The old name, until the code outside uses the new one.
ExplicitCacheDecoder_V1 = ExplicitCacheDecoder


def write_row_and_read_layer(
    cache: torch.Tensor, layer_index: int, row: torch.Tensor, position: torch.Tensor
) -> torch.Tensor:
    """Writes a layer's row [1, HEAD_COUNT, 1, HEAD_DIM], padded, into cache [LAYER_COUNT, HEAD_COUNT, DECODER_STEP_COUNT,
    PADDED_ROW_WIDTH] at `position`, in place, and returns that layer's rows without their padding.

    Every axis is named: with "...", coremltools 9.0 puts the slice on the first axis.
    """
    padded_row = functional.pad(row, (0, PADDED_ROW_WIDTH - HEAD_DIM))
    cache[layer_index : layer_index + 1, :, position : position + 1, :] = padded_row
    return cache[layer_index : layer_index + 1, :, :, :HEAD_DIM]


def project_to_heads(
    attention: MoonshineStreamingAttention, projection: nn.Linear, hidden_states: torch.Tensor
) -> torch.Tensor:
    """One token's [1, 1, 320] as [1, HEAD_COUNT, 1, HEAD_DIM]."""
    return split_into_heads(attention, projection(hidden_states))


def rotate(heads: torch.Tensor, rotary_cos: torch.Tensor, rotary_sin: torch.Tensor) -> torch.Tensor:
    """HF's apply_rotary_pos_emb for one position, with cos and sin laid out by make_rotary_tables."""
    return heads * rotary_cos + rotate_half(heads) * rotary_sin


def attend(
    attention: MoonshineStreamingAttention,
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """queries [1, HEAD_COUNT, 1, HEAD_DIM], keys and values [1, HEAD_COUNT, rows, HEAD_DIM]. Returns [1, 1, 320]."""
    attention_output, _ = sdpa_attention_forward(
        attention, queries, keys, values, attention_mask, dropout=0.0, scaling=attention.scaling, is_causal=False
    )
    return attention.o_proj(attention_output.reshape(1, 1, -1).contiguous())


def raise_if_shapes_differ(layers: nn.ModuleList) -> None:
    attentions = [attention for layer in layers for attention in (layer.self_attn, layer.encoder_attn)]
    shapes = {(attention.config.num_key_value_heads, attention.head_dim) for attention in attentions}
    if len(layers) != LAYER_COUNT or shapes != {(HEAD_COUNT, HEAD_DIM)}:
        raise ValueError(f"expected {LAYER_COUNT} layers of {HEAD_COUNT} heads of {HEAD_DIM}, got {len(layers)}, {shapes}")


def make_step_inputs(
    token_id: int, position: int, rotary_tables: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    """What changes with every step, in the decoders' argument order, for a token at `position`."""
    rotary_cos, rotary_sin = rotary_tables
    return (
        torch.tensor([[token_id]], dtype=torch.int32),
        torch.tensor([position], dtype=torch.int32),
        rotary_cos[position : position + 1],
        rotary_sin[position : position + 1],
        make_self_attention_mask(position),
    )


def run_decoder_steps(
    decoder: StatefulDecoder_V1,
    token_ids: list[int],
    rotary_tables: tuple[torch.Tensor, torch.Tensor],
    cross_attention_mask: torch.Tensor,
    cross_attention_input: tuple[torch.Tensor, ...],
) -> Iterator[torch.Tensor]:
    """Feeds token_ids one per step, from position 0, as the caller does. Yields each step's logits [1, vocabulary]."""
    for position, token_id in enumerate(token_ids):
        with torch.no_grad():
            yield decoder(
                *make_step_inputs(token_id, position, rotary_tables), cross_attention_mask, *cross_attention_input
            )

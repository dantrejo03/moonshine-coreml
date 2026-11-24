"""The self-attention cache: one token per decoder call, with every input and output a fixed shape.

CrossAttentionCachedDecoder gets every token so far on every call, so its token input grows: a flexible shape. On the
watch only step 1 (1 token, the default shape) ran on the Neural Engine; every later step ran on the CPU (README, stage
8), likely because only the default shape gets a Neural Engine program.
HF's generate() instead feeds one token per step and keeps each layer's self-attention keys and values for the tokens
before it (EncoderDecoderCache.self_attention_cache). SelfAttentionCachedDecoder does the same with fixed shapes:

  - the new token, and its position as a one-hot vector over SELF_ATTENTION_CACHE_SLOT_COUNT slots, which picks the
    token's rotary cos and sin from a table precomputed in float32 (no cos or sin of angles up to 226 in float16);
  - the self-attention cache: keys and values for every slot, plus a mask marking the slots already filled. Slot p
    holds the token at position p;
  - the cross-attention cache and the encoder frame mask, as in stage 7. The cache's rows may be padded
    (PaddedCrossAttentionCacheBuilder); the decoder reads only each row's first head_dim numbers.

It returns the next token's scores and the new token's keys and values. The caller writes those into slot `position`
of its cache arrays and marks the slot filled: the model stays a pure function and the caller owns the cache.

    from moonshine_coreml.pytorch.self_attention_cache import SelfAttentionCachedDecoder
    logits, new_self_attention_keys, new_self_attention_values = SelfAttentionCachedDecoder(model)(
        token_id, position_one_hot, self_attention_keys, self_attention_values, self_attention_cache_mask,
        cross_attention_keys, cross_attention_values, encoder_frame_mask,
    )
"""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import (
    MoonshineStreamingAttention,
    apply_rotary_pos_emb,
)

from moonshine_coreml.pytorch.cross_attention_cache import (
    attend_to_cached_encoder_frames,
    raise_if_head_dim_is_padded,
    split_into_heads,
)
from moonshine_coreml.pytorch.decoder import MAX_DECODER_TOKEN_COUNT, build_cross_attention_mask

# One slot per position the transcript can reach. Positions run from 0 to MAX_DECODER_TOKEN_COUNT - 1.
SELF_ATTENTION_CACHE_SLOT_COUNT = MAX_DECODER_TOKEN_COUNT


class SelfAttentionCachedDecoder(nn.Module):
    """One decoder step: the newest token in, its scores for the next token and its own keys and values out.

    Like CrossAttentionCachedDecoder, HF's layer loop is written out, calling HF's own submodules. Self-attention is
    written out too: HF's attention module only reads and writes its Python cache object, and doesn't return the new
    keys and values.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out
        raise_if_head_dim_is_padded(self.decoder)
        # HF's rotary embedding computed once for every slot, in float32 as HF does it: each [slot count, rotary dims].
        with torch.no_grad():
            every_position = torch.arange(SELF_ATTENTION_CACHE_SLOT_COUNT)[None, :]
            rotary_cos, rotary_sin = self.decoder.rotary_emb(torch.zeros(1, dtype=torch.float32), every_position)
        self.register_buffer("rotary_cos_per_position", rotary_cos[0], persistent=False)
        self.register_buffer("rotary_sin_per_position", rotary_sin[0], persistent=False)

    def forward(
        self,
        token_id: torch.Tensor,
        position_one_hot: torch.Tensor,
        self_attention_keys: torch.Tensor,
        self_attention_values: torch.Tensor,
        self_attention_cache_mask: torch.Tensor,
        cross_attention_keys: torch.Tensor,
        cross_attention_values: torch.Tensor,
        encoder_frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        token_id:                  int32   [1, 1], the newest token (the start token on the first step).
        position_one_hot:          float   [1, SELF_ATTENTION_CACHE_SLOT_COUNT], 1 at the token's position, else 0.
        self_attention_keys:       float   [layer_count, head_count, SELF_ATTENTION_CACHE_SLOT_COUNT, head_dim] =
                                   [6, 8, 227, 40], slot p holding the keys this decoder returned for position p;
                                   self_attention_values the same. Slots not yet filled should hold zeros: the mask
                                   hides ordinary numbers, but NaN or very large ones (random x 10,000) change the Core
                                   ML packages' scores.
        self_attention_cache_mask: int32   [1, SELF_ATTENTION_CACHE_SLOT_COUNT], 1 for filled slots (those before the
                                   token's position), else 0.
        cross_attention_keys:      float   [6, 8, ENCODER_FRAME_COUNT, 40], from CrossAttentionCacheBuilder, or
                                   [6, 8, ENCODER_FRAME_COUNT, 64], from PaddedCrossAttentionCacheBuilder;
                                   cross_attention_values the same. Only each row's first 40 numbers are read.
        encoder_frame_mask:        int32   [1, ENCODER_FRAME_COUNT], the encoder's input mask.
        Returns logits:            float32 [1, vocabulary_size], scores for the next token; and
                new_self_attention_keys, new_self_attention_values: [6, 8, 1, 40], this token's, to go in its slot.
        """
        hidden_states = self.decoder.embed_tokens(token_id)
        # Picking a row by multiplying with a one-hot vector: exact, since every other row is multiplied by 0.
        # Shaped [1, 1, rotary dims], as HF's rotary embedding returns it for one position.
        rotary_position_embeddings = (
            (position_one_hot @ self.rotary_cos_per_position)[:, None, :],
            (position_one_hot @ self.rotary_sin_per_position)[:, None, :],
        )
        # The token sees the filled slots and itself, which comes after the slots.
        self_attention_mask = build_cross_attention_mask(
            torch.cat([self_attention_cache_mask.bool(), torch.ones(1, 1, dtype=torch.bool)], dim=1)
        )
        cross_attention_mask = build_cross_attention_mask(encoder_frame_mask.bool())
        new_keys_per_layer, new_values_per_layer = [], []
        for layer_index, layer in enumerate(self.decoder.layers):
            # Slicing one layer keeps a leading dimension of 1, which HF's attention reads as the batch.
            self_attention_output, new_keys, new_values = attend_with_self_attention_cache(
                layer.self_attn,
                layer.input_layernorm(hidden_states),
                rotary_position_embeddings,
                self_attention_keys[layer_index : layer_index + 1],
                self_attention_values[layer_index : layer_index + 1],
                self_attention_mask,
            )
            new_keys_per_layer.append(new_keys)
            new_values_per_layer.append(new_values)
            hidden_states = hidden_states + self_attention_output
            hidden_states = hidden_states + attend_to_cached_encoder_frames(
                layer.encoder_attn,
                layer.post_attention_layernorm(hidden_states),
                cross_attention_keys[layer_index : layer_index + 1, :, :, : layer.encoder_attn.head_dim],
                cross_attention_values[layer_index : layer_index + 1, :, :, : layer.encoder_attn.head_dim],
                cross_attention_mask,
            )
            hidden_states = hidden_states + layer.mlp(layer.final_layernorm(hidden_states))
        logits = self.proj_out(self.decoder.norm(hidden_states)[:, -1])
        return logits, torch.cat(new_keys_per_layer), torch.cat(new_values_per_layer)


def attend_with_self_attention_cache(
    self_attention: MoonshineStreamingAttention,
    hidden_states: torch.Tensor,
    rotary_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cached_keys: torch.Tensor,
    cached_values: torch.Tensor,
    self_attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HF's MoonshineStreamingAttention.forward for self-attention on one token, as generate() runs it after its first
    step: the token's keys and values are rotated, then attended to after the cached ones.

    hidden_states [1, 1, 320]; cached keys and values [1, head_count, slot count, head_dim]; self_attention_mask bool
    [1, 1, 1, slot count + 1]. Returns the attention output [1, 1, 320] and the token's keys and values
    [1, head_count, 1, head_dim], the keys rotated, as HF's cache stores them.
    """
    queries = split_into_heads(self_attention, self_attention.q_proj(hidden_states))
    new_keys = split_into_heads(self_attention, self_attention.k_proj(hidden_states))
    new_values = split_into_heads(self_attention, self_attention.v_proj(hidden_states))
    rotary_cos, rotary_sin = rotary_position_embeddings
    queries, new_keys = apply_rotary_pos_emb(queries, new_keys, rotary_cos, rotary_sin)
    attention_output, _ = sdpa_attention_forward(
        self_attention,
        queries,
        torch.cat([cached_keys, new_keys], dim=2),
        torch.cat([cached_values, new_values], dim=2),
        self_attention_mask,
        dropout=0.0,
        scaling=self_attention.scaling,
        is_causal=False,
    )
    return self_attention.o_proj(attention_output.reshape(1, 1, -1).contiguous()), new_keys, new_values


@dataclass(frozen=True)
class SelfAttentionCachedDecoderStep:
    """One call of SelfAttentionCachedDecoder: what it was given, in its argument order, and what it returned."""

    inputs: tuple[torch.Tensor, ...]
    logits: torch.Tensor  # [1, vocabulary]
    new_self_attention_keys: torch.Tensor  # [layer_count, head_count, 1, head_dim]
    new_self_attention_values: torch.Tensor


def run_self_attention_cached_decoder_steps(
    self_attention_cached_decoder: SelfAttentionCachedDecoder,
    token_ids: torch.Tensor,
    cross_attention_keys: torch.Tensor,
    cross_attention_values: torch.Tensor,
    encoder_frame_mask: torch.Tensor,
) -> Iterator[SelfAttentionCachedDecoderStep]:
    """Feeds token_ids [1, token count] one per step, as the caller does: the cache starts empty (zeros, all slots
    unfilled), and after each step the token's keys and values go into slot `position`, which is then marked filled.
    Each step's inputs are copies, so they stay as they were when the step ran."""
    layer_count, head_count = cross_attention_keys.shape[:2]
    # Not the cross-attention cache's row width, which may be padded.
    head_dim = self_attention_cached_decoder.decoder.layers[0].self_attn.head_dim
    cache_shape = (layer_count, head_count, SELF_ATTENTION_CACHE_SLOT_COUNT, head_dim)
    self_attention_keys, self_attention_values = torch.zeros(cache_shape), torch.zeros(cache_shape)
    self_attention_cache_mask = torch.zeros(1, SELF_ATTENTION_CACHE_SLOT_COUNT, dtype=torch.int32)
    for position in range(token_ids.shape[1]):
        position_one_hot = torch.zeros(1, SELF_ATTENTION_CACHE_SLOT_COUNT)
        position_one_hot[0, position] = 1
        inputs = (
            token_ids[:, position : position + 1],
            position_one_hot,
            self_attention_keys.clone(),
            self_attention_values.clone(),
            self_attention_cache_mask.clone(),
            cross_attention_keys,
            cross_attention_values,
            encoder_frame_mask,
        )
        with torch.no_grad():
            logits, new_keys, new_values = self_attention_cached_decoder(*inputs)
        yield SelfAttentionCachedDecoderStep(inputs, logits, new_keys, new_values)
        self_attention_keys[:, :, position : position + 1] = new_keys
        self_attention_values[:, :, position : position + 1] = new_values
        self_attention_cache_mask[0, position] = 1

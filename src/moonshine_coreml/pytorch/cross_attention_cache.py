"""The cross-attention cache: each decoder layer's keys and values for the encoder frames, made once per transcription.

Each decoder layer attends to the encoder frames through keys and values projected from them. The frames don't change
during a transcription, so neither do those keys and values. HF's generate() computes them on its first step and reuses
them after (EncoderDecoderCache.cross_attention_cache). BaselineDecoder recomputes them on every step. Here
CrossAttentionCacheBuilder computes them once, and CrossAttentionCachedDecoder reads them on every step.

The self-attention cache is not here yet: the decoder still gets every token so far, as BaselineDecoder does.

PaddedCrossAttentionCacheBuilder makes the same cache with each row padded to PADDED_CROSS_ATTENTION_ROW_WIDTH numbers.

    from moonshine_coreml.pytorch.cross_attention_cache import CrossAttentionCacheBuilder, CrossAttentionCachedDecoder
    cross_attention_keys, cross_attention_values = CrossAttentionCacheBuilder(model)(encoder_frames)
    logits = CrossAttentionCachedDecoder(model)(
        token_ids, cross_attention_keys, cross_attention_values, encoder_frame_mask
    )
"""

import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import MoonshineStreamingAttention

from moonshine_coreml.pytorch.decoder import build_causal_attention_mask, build_cross_attention_mask

# A padded cache row: a head's 40 numbers (head_dim), then zeros. The Neural Engine keeps rows of 40 in 64 (README, stage
# 8), and Core ML re-lays out 40-wide cache inputs on every decoder step (README, stage 9).
PADDED_CROSS_ATTENTION_ROW_WIDTH = 64


class CrossAttentionCacheBuilder(nn.Module):
    """Encoder frames in, every decoder layer's cross-attention keys and values out. Runs once per transcription."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        raise_if_head_dim_is_padded(self.decoder)

    def forward(self, encoder_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        encoder_frames: float32 [1, ENCODER_FRAME_COUNT, 320], from BaselineEncoder.
        Returns cross_attention_keys and cross_attention_values, each float32
        [layer_count, head_count, ENCODER_FRAME_COUNT, head_dim] = [6, 8, 1750, 40]. Padding frames get keys and values
        too; the decoder's frame mask makes it ignore them.
        """
        frame_count = encoder_frames.shape[1]
        # What HF's decoder does to the frames before its layers: adds a learned embedding for each frame's position,
        # then projects to the decoder's width (Identity for this model, where both are 320). HF adds in place; this
        # makes a new tensor, so the caller's frames stay untouched.
        positioned_frames = self.decoder.proj(encoder_frames + self.decoder.pos_emb.weight[:frame_count])
        keys_per_layer, values_per_layer = [], []
        for layer in self.decoder.layers:
            encoder_attention = layer.encoder_attn
            keys_per_layer.append(split_into_heads(encoder_attention, encoder_attention.k_proj(positioned_frames)))
            values_per_layer.append(split_into_heads(encoder_attention, encoder_attention.v_proj(positioned_frames)))
        return torch.cat(keys_per_layer), torch.cat(values_per_layer)


class PaddedCrossAttentionCacheBuilder(CrossAttentionCacheBuilder):
    """CrossAttentionCacheBuilder's keys and values with zeros after each row's head_dim numbers, up to
    PADDED_CROSS_ATTENTION_ROW_WIDTH: each [6, 8, 1750, 64]. The decoder never reads the padding."""

    def forward(self, encoder_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = super().forward(encoder_frames)
        padding_width = PADDED_CROSS_ATTENTION_ROW_WIDTH - self.decoder.layers[0].encoder_attn.head_dim
        return functional.pad(keys, (0, padding_width)), functional.pad(values, (0, padding_width))


class CrossAttentionCachedDecoder(nn.Module):
    """BaselineDecoder with cross-attention reading the cache instead of projecting the encoder frames on every call.

    HF's decoder forward always projects the frames it is given; its only way to skip that is its Python cache object,
    which also drives self-attention caching and position ids. So its layer loop is written out here, calling HF's own
    submodules for everything but the cross-attention keys and values.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out
        raise_if_head_dim_is_padded(self.decoder)

    def forward(
        self,
        token_ids: torch.Tensor,
        cross_attention_keys: torch.Tensor,
        cross_attention_values: torch.Tensor,
        encoder_frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        token_ids:              int32   [1, token_count], starting with the start-of-transcript token.
        cross_attention_keys:   float32 [layer_count, head_count, ENCODER_FRAME_COUNT, head_dim], from
                                CrossAttentionCacheBuilder; cross_attention_values the same.
        encoder_frame_mask:     int32   [1, ENCODER_FRAME_COUNT], the encoder's input mask; frames marked 0 are ignored.
        Returns logits:         float32 [1, vocabulary_size], scores for the token after the last one.
        """
        # HF's MoonshineStreamingDecoder.forward, without its cache: positions start at 0, and both masks are the
        # ready-made ones BaselineDecoder passes.
        token_count = token_ids.shape[1]
        hidden_states = self.decoder.embed_tokens(token_ids)
        position_ids = torch.arange(token_count)[None, :]
        rotary_position_embeddings = self.decoder.rotary_emb(hidden_states, position_ids=position_ids)
        causal_attention_mask = build_causal_attention_mask(token_count)
        cross_attention_mask = build_cross_attention_mask(encoder_frame_mask.bool())
        for layer_index, layer in enumerate(self.decoder.layers):
            # HF's MoonshineStreamingDecoderLayer.forward: self-attention, cross-attention and the MLP, each on the
            # layer-normed hidden states and added back to them.
            self_attention_output, _ = layer.self_attn(
                hidden_states=layer.input_layernorm(hidden_states),
                position_embeddings=rotary_position_embeddings,
                attention_mask=causal_attention_mask,
            )
            hidden_states = hidden_states + self_attention_output
            # Slicing one layer keeps a leading dimension of 1, which HF's attention reads as the batch.
            hidden_states = hidden_states + attend_to_cached_encoder_frames(
                layer.encoder_attn,
                layer.post_attention_layernorm(hidden_states),
                cross_attention_keys[layer_index : layer_index + 1],
                cross_attention_values[layer_index : layer_index + 1],
                cross_attention_mask,
            )
            hidden_states = hidden_states + layer.mlp(layer.final_layernorm(hidden_states))
        return self.proj_out(self.decoder.norm(hidden_states)[:, -1])


def attend_to_cached_encoder_frames(
    encoder_attention: MoonshineStreamingAttention,
    hidden_states: torch.Tensor,
    cached_keys: torch.Tensor,
    cached_values: torch.Tensor,
    cross_attention_mask: torch.Tensor,
) -> torch.Tensor:
    """HF's MoonshineStreamingAttention.forward for cross-attention, on the path generate() takes after its first step,
    where the keys and values come from the cache. hidden_states [1, token_count, 320]; cached keys and values
    [1, head_count, frame_count, head_dim]. Returns [1, token_count, 320]."""
    batch_size, token_count = hidden_states.shape[:-1]
    queries = split_into_heads(encoder_attention, encoder_attention.q_proj(hidden_states))
    attention_output, _ = sdpa_attention_forward(
        encoder_attention,
        queries,
        cached_keys,
        cached_values,
        cross_attention_mask,
        dropout=0.0,
        scaling=encoder_attention.scaling,
        is_causal=False,
    )
    return encoder_attention.o_proj(attention_output.reshape(batch_size, token_count, -1).contiguous())


def split_into_heads(attention: MoonshineStreamingAttention, projected_states: torch.Tensor) -> torch.Tensor:
    """[1, length, head_count * head_dim] → [1, head_count, length, head_dim], as HF's attention splits projections."""
    return projected_states.view(
        projected_states.shape[0], -1, attention.config.num_key_value_heads, attention.head_dim
    ).transpose(1, 2)


def raise_if_head_dim_is_padded(decoder: nn.Module) -> None:
    """HF pads each head's queries, keys and values when the config sets pad_head_dim_to_multiple_of. This model
    doesn't, so the attention written out here (attend_to_cached_encoder_frames, and stage 9's
    attend_with_self_attention_cache) leaves that out."""
    for layer in decoder.layers:
        if layer.encoder_attn.head_dim_padding or layer.self_attn.head_dim_padding:
            raise NotImplementedError("attention head dim padding (pad_head_dim_to_multiple_of) is not supported")

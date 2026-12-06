"""Supporting code for pytorch.py: what its components are made of, and what prepares their inputs. Doesn't import
pytorch.py.

The first section is copied from the baseline (versions/baseline/pytorch.py) and from the stages, so that V1 imports
no other version."""

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy
import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import causal_mask_function
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import (
    MoonshineStreamingAttention,
    rotate_half,
    sliding_window_mask_function,
)

from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE, SAMPLES_PER_FRAME, max_token_count_for_audio

# ---------------------------------------------------------------------------------------------------------------------
# From the baseline and the stages: the fixed input length, its masks, and cross-attention from cached keys and values
# ---------------------------------------------------------------------------------------------------------------------


# Core ML is simplest and fastest with fixed input shapes, so the encoder always takes this many samples.
# Shorter clips are zero-padded. 35 s is the shortest whole number of seconds that fits every LibriSpeech
# test-clean clip (the longest is 34.96 s).
FIXED_AUDIO_SECONDS = 35
FIXED_AUDIO_SAMPLE_COUNT = FIXED_AUDIO_SECONDS * SAMPLE_RATE
assert FIXED_AUDIO_SAMPLE_COUNT % SAMPLES_PER_FRAME == 0


def count_real_encoder_frames(sample_count: int) -> int:
    """How many encoder frames HF makes from a clip of this many samples, when it gets the clip unpadded.

    The clip is rounded up to whole 5 ms frames, then each of the embedder's two stride-2 convolutions
    halves the count, rounding up. Integer arithmetic, done by the caller (later, Swift), not inside the model.
    """
    frame_count = (sample_count + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
    frame_count = (frame_count - 1) // 2 + 1
    return (frame_count - 1) // 2 + 1


ENCODER_FRAME_COUNT = count_real_encoder_frames(FIXED_AUDIO_SAMPLE_COUNT)

# The longest transcript allowed for the fixed 35 s encoder input, start token included.
MAX_DECODER_TOKEN_COUNT = max_token_count_for_audio(FIXED_AUDIO_SAMPLE_COUNT)


def prepare_encoder_inputs(audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """The encoder's inputs for one clip.

    audio_samples:      float32 [1, FIXED_AUDIO_SAMPLE_COUNT], the clip then zeros.
    encoder_frame_mask: int32   [1, ENCODER_FRAME_COUNT], 1 for each encoder frame HF makes from the clip, 0 after.
    """
    sample_count = len(audio_samples)
    if sample_count > FIXED_AUDIO_SAMPLE_COUNT:
        raise ValueError(f"clip is {sample_count / SAMPLE_RATE:.2f} s; the encoder takes at most {FIXED_AUDIO_SECONDS} s")
    audio_input = torch.zeros(1, FIXED_AUDIO_SAMPLE_COUNT)
    audio_input[0, :sample_count] = torch.from_numpy(audio_samples)
    encoder_frame_mask = torch.zeros(1, ENCODER_FRAME_COUNT, dtype=torch.int32)
    encoder_frame_mask[0, : count_real_encoder_frames(sample_count)] = 1
    return audio_input, encoder_frame_mask


def build_window_attention_mask(real_frame_mask: torch.Tensor, sliding_window: list[int]) -> torch.Tensor:
    """The mask HF's create_bidirectional_mask makes for one layer: padding frames are hidden, and each frame
    sees only its window of neighbours. bool [1, 1, frame_count, frame_count], True where attention is allowed.

    HF builds it with torch.vmap, which torch.jit.trace cannot record, so conversion fails. This calls the same
    window function on broadcast frame indices instead, as HF's own non-vmap path does.
    """
    frame_indices = torch.arange(real_frame_mask.shape[1])
    in_window = sliding_window_mask_function(sliding_window)(None, None, frame_indices[:, None], frame_indices[None, :])
    return in_window[None, None, :, :] & real_frame_mask[:, None, None, :]


def build_causal_attention_mask(token_count: int) -> torch.Tensor:
    """Self-attention: each token sees itself and the tokens before it. bool [1, 1, token_count, token_count]."""
    token_indices = torch.arange(token_count)
    return causal_mask_function(None, None, token_indices[:, None], token_indices[None, :])[None, None, :, :]


def build_cross_attention_mask(real_frame_mask: torch.Tensor) -> torch.Tensor:
    """Cross-attention: every token sees every real encoder frame. bool [1, 1, 1, frame_count], broadcast over tokens."""
    return real_frame_mask[:, None, None, :]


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
    doesn't, so the attention written out here leaves that out."""
    for layer in decoder.layers:
        if layer.encoder_attn.head_dim_padding or layer.self_attn.head_dim_padding:
            raise NotImplementedError("attention head dim padding (pad_head_dim_to_multiple_of) is not supported")


AUDIO_FRAME_COUNT = FIXED_AUDIO_SAMPLE_COUNT // SAMPLES_PER_FRAME
# Added to an attention score that isn't allowed. Scores reach 675 on speech, and two of these still fit in float16.
DISALLOWED_SCORE = -1e4


# ---------------------------------------------------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------------------------------------------------


# How OverlappingChunkEncoder and CachedChunkEncoder take a clip, in encoder frames (20 ms) unless the name says
# otherwise.
ENCODER_LAYER_COUNT = 6
ENCODER_CHUNK_FRAME_COUNT = 256
AUDIO_FRAMES_PER_ENCODER_FRAME = 4  # the two stride-2 convolutions
# A chunk's last frames can't see all 4 frames ahead that each of the 4 lookahead layers looks, so they are wrong.
LOOKAHEAD_FRAME_COUNT = 16
# Frames of the past a layer looks at (16 in the paper's window).
PAST_FRAMES_PER_LAYER = 16
# A later chunk's first frames are wrong too. The convolutions see zeros instead of the past, which spoils 3 frames, and
# then every layer spoils the 16 after the frames that were already wrong.
OVERLAP_FRAME_COUNT = 3 + PAST_FRAMES_PER_LAYER * ENCODER_LAYER_COUNT
# What a chunk that isn't the clip's last keeps, and where the cache for the next one starts in it.
NEW_FRAME_COUNT = ENCODER_CHUNK_FRAME_COUNT - LOOKAHEAD_FRAME_COUNT
FIRST_CACHED_FRAME = NEW_FRAME_COUNT - PAST_FRAMES_PER_LAYER


class EncoderState(NamedTuple):
    """What CachedChunkEncoder hands from one chunk to the next: what the frames just before it left behind. Replaced by
    every chunk, so it never grows."""

    first_convolution_inputs: torch.Tensor  # [1, 320, 1, 4]
    second_convolution_inputs: torch.Tensor  # [1, 640, 1, 4]
    keys: torch.Tensor  # [6, 320, 1, 16], one row per layer
    values: torch.Tensor  # [6, 320, 1, 16]


def make_first_state() -> EncoderState:
    """The state at the start of a clip. The convolutions' zeros are HF's padding. encode_with_cache hides the keys and
    values, so any would do."""
    return EncoderState(
        first_convolution_inputs=torch.zeros(1, 320, 1, 4),
        second_convolution_inputs=torch.zeros(1, 640, 1, 4),
        keys=torch.zeros(ENCODER_LAYER_COUNT, 320, 1, PAST_FRAMES_PER_LAYER),
        values=torch.zeros(ENCODER_LAYER_COUNT, 320, 1, PAST_FRAMES_PER_LAYER),
    )


class EncoderChunk(NamedTuple):
    """One call's 256 frames, from first_frame, and which of them to keep. All counted from the start of the clip."""

    first_frame: int
    first_kept_frame: int
    end_of_kept_frames: int  # one past the last kept frame

    def kept_part(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        start, end = self.first_kept_frame - self.first_frame, self.end_of_kept_frames - self.first_frame
        return encoder_frames[..., start:end]


def plan_chunks(real_frame_count: int, overlap_frame_count: int) -> list[EncoderChunk]:
    """The calls that cover a clip. Each drops its last LOOKAHEAD_FRAME_COUNT frames, except the one the clip ends in.
    Each after the first starts overlap_frame_count before the frames it keeps."""
    if real_frame_count < 1:
        raise ValueError(f"a clip has at least 1 encoder frame, got {real_frame_count}")
    chunks = []
    first_kept_frame = 0
    while first_kept_frame < real_frame_count:
        first_frame = first_kept_frame - overlap_frame_count if chunks else 0
        end_of_chunk = first_frame + ENCODER_CHUNK_FRAME_COUNT
        is_last = end_of_chunk >= real_frame_count
        end_of_kept_frames = real_frame_count if is_last else end_of_chunk - LOOKAHEAD_FRAME_COUNT
        chunks.append(EncoderChunk(first_frame, first_kept_frame, end_of_kept_frames))
        first_kept_frame = end_of_kept_frames
    return chunks


def take_audio_frames(channels_first_audio_frames: torch.Tensor, first_frame: int) -> torch.Tensor:
    """The 5 ms frames of the chunk that starts at encoder frame first_frame, zero-padded past the end:
    [1, 80, 1, 1024]."""
    first_audio_frame = first_frame * AUDIO_FRAMES_PER_ENCODER_FRAME
    audio_frame_count = ENCODER_CHUNK_FRAME_COUNT * AUDIO_FRAMES_PER_ENCODER_FRAME
    audio_frames = channels_first_audio_frames[..., first_audio_frame : first_audio_frame + audio_frame_count]
    return functional.pad(audio_frames, (0, audio_frame_count - audio_frames.shape[3]))


def make_key_mask(remaining_real_frame_count: int) -> torch.Tensor:
    """float32 [1, 256, 1, 1]: 0 for each frame of the chunk that is in the clip, DISALLOWED_SCORE for padding.

    remaining_real_frame_count: the clip's real frames from the chunk's first frame on, possibly more than 256.
    """
    key_mask = torch.zeros(1, ENCODER_CHUNK_FRAME_COUNT, 1, 1)
    key_mask[:, remaining_real_frame_count:] = DISALLOWED_SCORE
    return key_mask


def check_chunk_constants(sliding_windows: list[list[int]]) -> None:
    """Raises if the constants above don't fit the encoder's windows. A window [left, right] sees left - 1 frames before
    and right - 1 after, or none after when right is 0."""
    frames_before = [left - 1 for left, _ in sliding_windows]
    frames_after = [max(right - 1, 0) for _, right in sliding_windows]
    if frames_before != [PAST_FRAMES_PER_LAYER] * ENCODER_LAYER_COUNT or sum(frames_after) != LOOKAHEAD_FRAME_COUNT:
        raise ValueError(f"the chunk constants don't fit windows {sliding_windows}")


class ChunkEncoderFront(nn.Module):
    """Encoder's linear layer and two convolutions: 5 ms frames in, the first attention layer's input out."""

    def __init__(self, hugging_face_embedder: nn.Module):
        super().__init__()
        self.linear = make_pointwise_convolution(hugging_face_embedder.linear)
        self.first_convolution = make_convolution_over_frames(hugging_face_embedder.conv1)
        self.second_convolution = make_convolution_over_frames(hugging_face_embedder.conv2)
        # How many earlier inputs each convolution reaches back to.
        self.first_input_count = hugging_face_embedder.conv1.left_pad
        self.second_input_count = hugging_face_embedder.conv2.left_pad

    def zero_convolution_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Each convolution's earlier inputs at the start of a clip, as HF pads them: [1, 320, 1, 4], [1, 640, 1, 4]."""
        return (
            torch.zeros(1, self.first_convolution.in_channels, 1, self.first_input_count),
            torch.zeros(1, self.second_convolution.in_channels, 1, self.second_input_count),
        )

    def forward(
        self,
        channels_first_audio_frames: torch.Tensor,
        earlier_first_inputs: torch.Tensor,
        earlier_second_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the hidden states [1, 320, 1, 256], and what went into each convolution from this chunk, without
        the earlier inputs: [1, 320, 1, 1024] and [1, 640, 1, 512]."""
        # SiLU is converted to Core ML as its tanh form (coreml_tools/conversion.py), like Encoder's.
        first_inputs = functional.silu(self.linear(channels_first_audio_frames))
        second_inputs = functional.silu(self.first_convolution(torch.cat([earlier_first_inputs, first_inputs], dim=3)))
        hidden_states = self.second_convolution(torch.cat([earlier_second_inputs, second_inputs], dim=3))
        return hidden_states, first_inputs, second_inputs


class WindowMasks(nn.Module):
    """Which keys each query may look at, as a number added to its scores: [1, keys, 1, queries], the layout of the
    scores. Keys are the past frames then the chunk's 256, queries only the chunk's. The same for every chunk."""

    def __init__(self, sliding_windows: list[list[int]], past_key_frame_count: int):
        super().__init__()
        self.sliding_windows = [tuple(window) for window in sliding_windows]
        distinct_windows = sorted(set(self.sliding_windows))
        self.window_index_by_layer = [distinct_windows.index(window) for window in self.sliding_windows]
        key_positions = torch.arange(-past_key_frame_count, ENCODER_CHUNK_FRAME_COUNT)[:, None]
        query_positions = torch.arange(ENCODER_CHUNK_FRAME_COUNT)[None, :]
        frames_back = query_positions - key_positions
        for window_index, (left, right) in enumerate(distinct_windows):
            # The same rule as HF's sliding_window_mask_function.
            is_visible = ((frames_back >= 0) & (frames_back < left)) | ((frames_back < 0) & (-frames_back < right))
            window_mask = torch.where(is_visible, 0.0, DISALLOWED_SCORE)[None, :, None, :]
            self.register_buffer(f"window_mask_{window_index}", window_mask, persistent=False)
        self.distinct_window_count = len(distinct_windows)

    def forward(self, key_mask: torch.Tensor) -> list[torch.Tensor]:
        """Each layer's mask, with the keys hidden by key_mask [1, keys, 1, 1] hidden too."""
        masks = [getattr(self, f"window_mask_{index}") + key_mask for index in range(self.distinct_window_count)]
        return [masks[window_index] for window_index in self.window_index_by_layer]


class ChunkEncoderLayer(nn.Module):
    """One attention layer of HF's encoder: attention then feed-forward, each after a norm and added to its input."""

    def __init__(self, hugging_face_layer: nn.Module):
        super().__init__()
        attention = hugging_face_layer.self_attn
        if attention.num_key_value_groups != 1:
            raise ValueError("heads that share keys and values aren't supported")
        self.head_dim = attention.head_dim
        self.score_scale = attention.scaling
        self.attention_norm = ChannelLayerNorm(hugging_face_layer.input_layernorm)
        self.query_projection = make_pointwise_convolution(attention.q_proj)
        self.key_projection = make_pointwise_convolution(attention.k_proj)
        self.value_projection = make_pointwise_convolution(attention.v_proj)
        self.output_projection = make_pointwise_convolution(attention.o_proj)
        self.feed_forward_norm = ChannelLayerNorm(hugging_face_layer.post_attention_layernorm)
        self.first_feed_forward = make_pointwise_convolution(hugging_face_layer.mlp.fc1)
        self.activation = hugging_face_layer.mlp.activation_fn
        self.second_feed_forward = make_pointwise_convolution(hugging_face_layer.mlp.fc2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_keys: torch.Tensor | None = None,
        past_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        hidden_states:          [1, 320, 1, 256]
        attention_mask:         [1, keys, 1, 256]
        past_keys, past_values: [1, 320, 1, past frames], or None to look at the chunk only.
        Returns the new hidden states, and the chunk's keys and values without the past's, [1, 320, 1, 256] each.
        """
        normalized_states = self.attention_norm(hidden_states)
        queries = self.query_projection(normalized_states)
        keys = self.key_projection(normalized_states)
        values = self.value_projection(normalized_states)
        all_keys = keys if past_keys is None else torch.cat([past_keys, keys], dim=3)
        all_values = values if past_values is None else torch.cat([past_values, values], dim=3)
        attended = self.attend_per_head(queries, all_keys, all_values, attention_mask)
        hidden_states = hidden_states + self.output_projection(attended)

        feed_forward_states = self.first_feed_forward(self.feed_forward_norm(hidden_states))
        hidden_states = hidden_states + self.second_feed_forward(self.activation(feed_forward_states))
        return hidden_states, keys, values

    def attend_per_head(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Each head's attention on its own 40 channels, then joined: [1, 320, 1, queries]. The einsums are Apple's. The
        scores are [1, keys, 1, queries], so the softmax, over the keys, is on axis 1."""
        head_outputs = []
        for head_queries, head_keys, head_values in zip(
            queries.split(self.head_dim, dim=1),
            keys.transpose(1, 3).split(self.head_dim, dim=3),
            values.split(self.head_dim, dim=1),
            strict=True,
        ):
            scores = torch.einsum("bchq,bkhc->bkhq", head_queries, head_keys) * self.score_scale
            weights = (scores + attention_mask).softmax(dim=1)
            head_outputs.append(torch.einsum("bkhq,bchk->bchq", weights, head_values))
        return torch.cat(head_outputs, dim=1)


class ChannelLayerNorm(nn.Module):
    """HF's layer norm over the channels of [1, channels, 1, frames].

    Written in the form coremltools turns into Core ML's own layer_norm (fuse_layernorm_or_instancenorm, pattern 5).
    Values reach 3,000 before the last norm, and their squares don't fit in float16, but on a Mac's Neural Engine
    neither form overflowed, and forms that scale the values first were no more accurate. Not measured on the watch.
    """

    def __init__(self, hugging_face_norm: nn.Module):
        super().__init__()
        self.epsilon = hugging_face_norm.ln.eps
        scale = hugging_face_norm.gamma.detach() + hugging_face_norm.unit_offset
        self.register_buffer("scale", scale[None, :, None, None], persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        centered_states = hidden_states - hidden_states.mean(dim=1, keepdim=True)
        variance = (centered_states * centered_states).mean(dim=1, keepdim=True)
        return centered_states * (variance + self.epsilon).rsqrt() * self.scale


def make_pointwise_convolution(linear: nn.Linear) -> nn.Conv2d:
    """A 1x1 convolution over [1, channels, 1, frames] that does what linear does over [1, frames, channels]. Shares its
    weights."""
    convolution = nn.Conv2d(linear.in_features, linear.out_features, kernel_size=1, bias=linear.bias is not None)
    convolution.weight = nn.Parameter(linear.weight.detach()[:, :, None, None])
    if linear.bias is not None:
        convolution.bias = linear.bias
    return convolution


def make_convolution_over_frames(convolution_1d: nn.Conv1d) -> nn.Conv2d:
    """A convolution over the last axis of [1, channels, 1, frames] that does what convolution_1d does over
    [1, channels, frames]. Shares its weights. Doesn't pad: the caller does, as HF's causal convolution does outside."""
    convolution = nn.Conv2d(
        convolution_1d.in_channels,
        convolution_1d.out_channels,
        kernel_size=(1, convolution_1d.kernel_size[0]),
        stride=(1, convolution_1d.stride[0]),
        bias=convolution_1d.bias is not None,
    )
    convolution.weight = nn.Parameter(convolution_1d.weight.detach()[:, :, None, :])
    if convolution_1d.bias is not None:
        convolution.bias = convolution_1d.bias
    return convolution


# ---------------------------------------------------------------------------------------------------------------------
# Decoder. V1's own decoder takes one token per call, with the self-attention cache in the module's state.
#
# What is done where, so that nothing is computed more often than it changes:
#
# once per clip, outside:  prepare_decoder_inputs adds the audio positions to the encoder frames and makes the mask that
#                          hides the padding. With the cross-attention cache on, make_cross_attention_cache too.
# every step, outside:     the token's rotary cos and sin (a row of make_rotary_tables), and the mask of the cache rows
#                          that hold a token. The highest score is the next token.
# every step, DecoderStep: the token's embedding, the 6 layers and the scores.
#
# The cross-attention cache is one flag, uses_cross_attention_cache. It moves one piece,
# project_to_cross_attention_keys_and_values, from inside the step to before the loop. Nothing else differs.
#
# The shapes and the way the state is written are the earlier project's (~/moonshine-coreml-conversion, step5_decoder),
# which ran on the Series 9's Neural Engine: rows padded from 40 numbers to 64, one slice written per layer.
# ---------------------------------------------------------------------------------------------------------------------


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
PADDED_ROW_WIDTH = 64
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
    """One step, without saying where the self-attention cache is kept. StatefulDecoder keeps it in state; for the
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
    decoder: nn.Module,  # a StatefulDecoder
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


from typing import NamedTuple

import numpy
import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration

from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW, lookahead_layer_indices, set_encoder_window
from moonshine_coreml.hugging_face_model import (
    END_OF_TRANSCRIPT_TOKEN_ID,
    SAMPLES_PER_FRAME,
    START_OF_TRANSCRIPT_TOKEN_ID,
    max_token_count_for_audio,
)
from moonshine_coreml.pytorch.models.baseline import (
    ENCODER_FRAME_COUNT,
    FIXED_AUDIO_SAMPLE_COUNT,
    BaselineDecoder,
    build_window_attention_mask,
    prepare_encoder_inputs,
)
from moonshine_coreml.pytorch.models.v1_decoder import (
    DISALLOWED_SCORE,
    MAX_RECORDING_SAMPLE_COUNT,
    MAX_RECORDING_SECONDS,
    SELF_ATTENTION_STATE_SHAPE,
    ExplicitCacheDecoder,
    PreparedDecoderInputs,
    make_cross_attention_cache,
    make_rotary_tables,
    make_step_inputs,
    prepare_decoder_inputs,
)

AUDIO_FRAME_COUNT = FIXED_AUDIO_SAMPLE_COUNT // SAMPLES_PER_FRAME

# How OverlappingChunkEncoder and CachedChunkEncoder take a clip, in encoder frames (20 ms) unless the name says
# otherwise.
ENCODER_LAYER_COUNT = 6
ENCODER_CHUNK_FRAME_COUNT = 256
AUDIO_FRAMES_PER_ENCODER_FRAME = 4  # the two stride-2 convolutions
# A chunk's last frames can't see all 4 frames ahead that each of the 4 lookahead layers looks, so they are wrong.
LOOKAHEAD_FRAME_COUNT = 16
# Frames of the past a layer looks at (window B's 16).
PAST_FRAMES_PER_LAYER = 16
# A later chunk's first frames are wrong too. The convolutions see zeros instead of the past, which spoils 3 frames, and
# then every layer spoils the 16 after the frames that were already wrong.
OVERLAP_FRAME_COUNT = 3 + PAST_FRAMES_PER_LAYER * ENCODER_LAYER_COUNT
# What a chunk that isn't the clip's last keeps, and where the cache for the next one starts in it.
NEW_FRAME_COUNT = ENCODER_CHUNK_FRAME_COUNT - LOOKAHEAD_FRAME_COUNT
FIRST_CACHED_FRAME = NEW_FRAME_COUNT - PAST_FRAMES_PER_LAYER


# ---------------------------------------------------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------------------------------------------------


class Base:

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        self.embedder = Embedder(model).eval()
        self.encoder = Encoder(model).eval()
        self.decoder = Decoder(model).eval()

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns the token ids: the start token, then the decoder's picks, ending with the end token unless the length
        cap stopped it first.
        """
        encoder_frames, encoder_frame_mask = self.encode(audio_samples)
        return self.decode(encoder_frames, encoder_frame_mask, max_token_count_for_audio(len(audio_samples)))

    @torch.no_grad()
    def encode(self, audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns encoder_frames: float32 [1, ENCODER_FRAME_COUNT, 320] = [1, 1750, 320], meaningless past the clip, and
        encoder_frame_mask: int32 [1, ENCODER_FRAME_COUNT], 1 for the clip's frames, which the decoder needs too.
        """
        padded_audio_samples, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
        normalized_audio_frames = self.embedder(padded_audio_samples)  # [1, 7000, 80]
        encoder_frames = self.encoder(normalized_audio_frames, encoder_frame_mask)
        return encoder_frames, encoder_frame_mask

    @torch.no_grad()
    def decode(
        self, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor, max_token_count: int
    ) -> list[int]:
        """Greedy: the highest score is the next token. Every step gives the decoder all the tokens so far.

        encoder_frames, encoder_frame_mask: from encode.
        max_token_count: the longest transcript, start token included.
        """
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits = self.decoder(torch.tensor([token_ids], dtype=torch.int32), encoder_frames, encoder_frame_mask)
            next_token_id = int(logits[0].argmax())
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids


class OverlappingChunks:

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        self.embedder = Embedder(model).eval()
        self.encoder = OverlappingChunkEncoder(model).eval()
        self.decoder = Decoder(model).eval()

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns the token ids: the start token, then the decoder's picks, ending with the end token unless the length
        cap stopped it first.
        """
        encoder_frames, encoder_frame_mask = self.encode(audio_samples)
        return self.decode(encoder_frames, encoder_frame_mask, max_token_count_for_audio(len(audio_samples)))

    @torch.no_grad()
    def encode(self, audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns encoder_frames: float32 [1, ENCODER_FRAME_COUNT, 320] = [1, 1750, 320], zeros past the clip, and
        encoder_frame_mask: int32 [1, ENCODER_FRAME_COUNT], 1 for the clip's frames, which the decoder needs too.
        """
        padded_audio_samples, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
        normalized_audio_frames = self.embedder(padded_audio_samples)  # [1, 7000, 80]
        channels_first_audio_frames = normalized_audio_frames.transpose(1, 2).unsqueeze(2)  # [1, 80, 1, 7000]
        real_frame_count = int(encoder_frame_mask.sum())
        real_frames = encode_with_overlap(self.encoder, channels_first_audio_frames, real_frame_count)
        # The decoder takes [1, 1750, 320]: the clip's frames, then zeros.
        encoder_frames = real_frames.squeeze(2).transpose(1, 2)
        encoder_frames = functional.pad(encoder_frames, (0, 0, 0, ENCODER_FRAME_COUNT - real_frame_count))
        return encoder_frames, encoder_frame_mask

    @torch.no_grad()
    def decode(
        self, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor, max_token_count: int
    ) -> list[int]:
        """Greedy: the highest score is the next token. Every step gives the decoder all the tokens so far.

        encoder_frames, encoder_frame_mask: from encode.
        max_token_count: the longest transcript, start token included.
        """
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits = self.decoder(torch.tensor([token_ids], dtype=torch.int32), encoder_frames, encoder_frame_mask)
            next_token_id = int(logits[0].argmax())
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids


class CachedChunks:

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        self.embedder = Embedder(model).eval()
        self.encoder = CachedChunkEncoder(model).eval()
        self.decoder = Decoder(model).eval()

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns the token ids: the start token, then the decoder's picks, ending with the end token unless the length
        cap stopped it first.
        """
        encoder_frames, encoder_frame_mask = self.encode(audio_samples)
        return self.decode(encoder_frames, encoder_frame_mask, max_token_count_for_audio(len(audio_samples)))

    @torch.no_grad()
    def encode(self, audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 35 s, unpadded.
        Returns encoder_frames: float32 [1, ENCODER_FRAME_COUNT, 320] = [1, 1750, 320], zeros past the clip, and
        encoder_frame_mask: int32 [1, ENCODER_FRAME_COUNT], 1 for the clip's frames, which the decoder needs too.
        """
        padded_audio_samples, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
        normalized_audio_frames = self.embedder(padded_audio_samples)  # [1, 7000, 80]
        channels_first_audio_frames = normalized_audio_frames.transpose(1, 2).unsqueeze(2)  # [1, 80, 1, 7000]
        real_frame_count = int(encoder_frame_mask.sum())
        real_frames = encode_with_cache(self.encoder, channels_first_audio_frames, real_frame_count)
        # The decoder takes [1, 1750, 320]: the clip's frames, then zeros.
        encoder_frames = real_frames.squeeze(2).transpose(1, 2)
        encoder_frames = functional.pad(encoder_frames, (0, 0, 0, ENCODER_FRAME_COUNT - real_frame_count))
        return encoder_frames, encoder_frame_mask

    @torch.no_grad()
    def decode(
        self, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor, max_token_count: int
    ) -> list[int]:
        """Greedy: the highest score is the next token. Every step gives the decoder all the tokens so far.

        encoder_frames, encoder_frame_mask: from encode.
        max_token_count: the longest transcript, start token included.
        """
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits = self.decoder(torch.tensor([token_ids], dtype=torch.int32), encoder_frames, encoder_frame_mask)
            next_token_id = int(logits[0].argmax())
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids


class CachedSelfAttention:

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        self.model = model  # for the audio positions, which prepare_decoder_inputs adds
        self.embedder = Embedder(model).eval()
        self.encoder = CachedChunkEncoder(model).eval()
        self.decoder = ExplicitCacheDecoder(model, uses_cross_attention_cache=False).eval()
        self.rotary_tables = make_rotary_tables(model)

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 15 s, unpadded.
        Returns the token ids: the start token, then the decoder's picks, ending with the end token unless the length
        cap stopped it first.
        """
        if len(audio_samples) > MAX_RECORDING_SAMPLE_COUNT:
            raise ValueError(f"clip has {len(audio_samples)} samples; it takes at most {MAX_RECORDING_SECONDS} s")
        prepared = self.encode(audio_samples)
        return self.decode(prepared, max_token_count_for_audio(len(audio_samples)))

    @torch.no_grad()
    def encode(self, audio_samples: numpy.ndarray) -> PreparedDecoderInputs:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 15 s, unpadded.
        Returns the encoder frames with the audio positions added, [1, DECODER_FRAME_COUNT, 320] = [1, 750, 320], zeros
        past the clip, and the mask that hides those zeros, [1, 1, 1, DECODER_FRAME_COUNT].
        """
        padded_audio_samples, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
        normalized_audio_frames = self.embedder(padded_audio_samples)  # [1, 7000, 80]
        channels_first_audio_frames = normalized_audio_frames.transpose(1, 2).unsqueeze(2)  # [1, 80, 1, 7000]
        real_frame_count = int(encoder_frame_mask.sum())
        real_frames = encode_with_cache(self.encoder, channels_first_audio_frames, real_frame_count)
        return prepare_decoder_inputs(self.model, real_frames.squeeze(2).transpose(1, 2))

    @torch.no_grad()
    def decode(self, prepared: PreparedDecoderInputs, max_token_count: int) -> list[int]:
        """Greedy: the highest score is the next token. Every step gives the decoder the newest token only, and the
        self-attention cache: the keys and values of the tokens before it.

        prepared: from encode.
        max_token_count: the longest transcript, start token included.
        """
        self_attention_keys = torch.zeros(SELF_ATTENTION_STATE_SHAPE)
        self_attention_values = torch.zeros(SELF_ATTENTION_STATE_SHAPE)
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits, self_attention_keys, self_attention_values = self.decoder(
                *make_step_inputs(token_ids[-1], len(token_ids) - 1, self.rotary_tables),
                prepared.cross_attention_mask,
                self_attention_keys,
                self_attention_values,
                prepared.positioned_encoder_frames,
            )
            next_token_id = int(logits[0].argmax())
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids


class CachedCrossAttention:

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        self.model = model  # for the audio positions and the cross-attention projections
        self.embedder = Embedder(model).eval()
        self.encoder = CachedChunkEncoder(model).eval()
        self.decoder = ExplicitCacheDecoder(model, uses_cross_attention_cache=True).eval()
        self.rotary_tables = make_rotary_tables(model)

    def transcribe_token_ids(self, audio_samples: numpy.ndarray) -> list[int]:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 15 s, unpadded.
        Returns the token ids: the start token, then the decoder's picks, ending with the end token unless the length
        cap stopped it first.
        """
        if len(audio_samples) > MAX_RECORDING_SAMPLE_COUNT:
            raise ValueError(f"clip has {len(audio_samples)} samples; it takes at most {MAX_RECORDING_SECONDS} s")
        prepared = self.encode(audio_samples)
        return self.decode(prepared, max_token_count_for_audio(len(audio_samples)))

    @torch.no_grad()
    def encode(self, audio_samples: numpy.ndarray) -> PreparedDecoderInputs:
        """
        audio_samples: float32 [sample_count], 16 kHz, one clip of at most 15 s, unpadded.
        Returns the encoder frames with the audio positions added, [1, DECODER_FRAME_COUNT, 320] = [1, 750, 320], zeros
        past the clip, and the mask that hides those zeros, [1, 1, 1, DECODER_FRAME_COUNT].
        """
        padded_audio_samples, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
        normalized_audio_frames = self.embedder(padded_audio_samples)  # [1, 7000, 80]
        channels_first_audio_frames = normalized_audio_frames.transpose(1, 2).unsqueeze(2)  # [1, 80, 1, 7000]
        real_frame_count = int(encoder_frame_mask.sum())
        real_frames = encode_with_cache(self.encoder, channels_first_audio_frames, real_frame_count)
        return prepare_decoder_inputs(self.model, real_frames.squeeze(2).transpose(1, 2))

    @torch.no_grad()
    def decode(self, prepared: PreparedDecoderInputs, max_token_count: int) -> list[int]:
        """Greedy: the highest score is the next token. Every step gives the decoder the newest token only, the
        self-attention cache (the keys and values of the tokens before it), and the cross-attention cache (the keys and
        values of the encoder frames, made once per clip).

        prepared: from encode.
        max_token_count: the longest transcript, start token included.
        """
        cross_attention_keys, cross_attention_values = make_cross_attention_cache(
            self.model, prepared.positioned_encoder_frames
        )
        self_attention_keys = torch.zeros(SELF_ATTENTION_STATE_SHAPE)
        self_attention_values = torch.zeros(SELF_ATTENTION_STATE_SHAPE)
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits, self_attention_keys, self_attention_values = self.decoder(
                *make_step_inputs(token_ids[-1], len(token_ids) - 1, self.rotary_tables),
                prepared.cross_attention_mask,
                self_attention_keys,
                self_attention_values,
                cross_attention_keys,
                cross_attention_values,
            )
            next_token_id = int(logits[0].argmax())
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
        return token_ids


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------


class Embedder(nn.Module):
    """Audio in, normalized 5 ms frames out: the first steps of HF's embedder."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        hugging_face_embedder = model.model.encoder.embedder
        self.normalize_frames = hugging_face_embedder.cmvn
        self.compress_with_asinh = hugging_face_embedder.comp

    def forward(self, audio_samples: torch.Tensor) -> torch.Tensor:
        """
        audio_samples: float32 [1, FIXED_AUDIO_SAMPLE_COUNT], 16 kHz, zero-padded at the end.
        Returns normalized_audio_frames: float32 [1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME] = [1, 7000, 80], one per
        5 ms. Frames past the clip are all zeros.
        """
        audio_frames = audio_samples.reshape(1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
        return self.compress_with_asinh(self.normalize_frames(audio_frames))


# The old name, until the code outside this file uses the new one.
Embedder_V1 = Embedder


class Encoder(nn.Module):
    """Normalized 5 ms frames in, encoder frames out: the linear layer, both convolutions, the 6 attention layers and
    the final norm.

    Sets window B on the model it wraps, and takes the frame mask from the caller and runs the convolutions without one,
    all as BaselineEncoder does and for the reasons given there.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
        hugging_face_encoder = model.model.encoder
        self.encoder_config = hugging_face_encoder.config
        self.linear = hugging_face_encoder.embedder.linear
        self.first_convolution = hugging_face_encoder.embedder.conv1
        self.second_convolution = hugging_face_encoder.embedder.conv2
        self.layers = hugging_face_encoder.layers
        self.final_norm = hugging_face_encoder.final_norm

    def forward(self, normalized_audio_frames: torch.Tensor, encoder_frame_mask: torch.Tensor) -> torch.Tensor:
        """
        normalized_audio_frames: float32 [1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME], from Embedder.
        encoder_frame_mask:      int32   [1, ENCODER_FRAME_COUNT], from prepare_encoder_inputs.
        Returns encoder_frames:  float32 [1, ENCODER_FRAME_COUNT, 320], one per 20 ms. Frames past the clip are finite
        but meaningless; the decoder ignores them through the same mask.
        """
        hidden_states = functional.silu(self.linear(normalized_audio_frames))
        # The convolutions run over time, so they want [1, channels, frames]. Each halves the frame count (7000 to 3500
        # to 1750) and returns its output and a mask, which is None without an input mask.
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states, _ = self.first_convolution(hidden_states)
        hidden_states, _ = self.second_convolution(functional.silu(hidden_states))
        hidden_states = hidden_states.transpose(1, 2)

        real_frame_mask = encoder_frame_mask.bool()
        for layer_index, encoder_layer in enumerate(self.layers):
            layer_attention_mask = build_window_attention_mask(
                real_frame_mask, self.encoder_config.sliding_windows[layer_index]
            )
            hidden_states = encoder_layer(hidden_states, attention_mask=layer_attention_mask)
        return self.final_norm(hidden_states)


# The old name, until the code outside this file uses the new one.
Encoder3_V1 = Encoder


class OverlappingChunkEncoder(nn.Module):
    """Encoder on one chunk of 256 encoder frames, in four-dimensional tensors [1, channels, 1, frames], the layout
    Apple recommends for the Neural Engine. Keeps nothing between chunks: encode_with_overlap joins them.

    Every layer has HF's weights with axes of size 1 added, so it does the same arithmetic as Encoder's. Linear
    layers are 1x1 convolutions. Attention is computed one head at a time, as in Apple's ml-ane-transformers. Masks are
    added to the scores, so there are no logical operations, which the Neural Engine doesn't have.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
        hugging_face_encoder = model.model.encoder
        check_chunk_constants(hugging_face_encoder.config.sliding_windows)
        self.front = EncoderFront4(hugging_face_encoder.embedder)
        self.layers = nn.ModuleList(EncoderLayer4(layer) for layer in hugging_face_encoder.layers)
        self.final_norm = ChannelLayerNorm(hugging_face_encoder.final_norm)
        self.window_masks = WindowMasks(hugging_face_encoder.config.sliding_windows, past_key_frame_count=0)

    def forward(self, channels_first_audio_frames: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        """
        channels_first_audio_frames: float32 [1, 80, 1, 1024], the chunk's 5 ms frames, then zeros past the clip.
        key_mask:                    float32 [1, 256, 1, 1], from make_key_mask.
        Returns encoder_frames:      float32 [1, 320, 1, 256], one per 20 ms. Only those encode_with_overlap keeps are
        right.
        """
        hidden_states, _, _ = self.front(channels_first_audio_frames, *self.front.zero_convolution_inputs())
        attention_masks = self.window_masks(key_mask)
        for layer, attention_mask in zip(self.layers, attention_masks, strict=True):
            hidden_states, _, _ = layer(hidden_states, attention_mask)
        return self.final_norm(hidden_states)


# The old name, until the code outside this file uses the new one.
Encoder4_V1 = OverlappingChunkEncoder


def encode_with_overlap(
    encoder: OverlappingChunkEncoder, channels_first_audio_frames: torch.Tensor, real_frame_count: int
) -> torch.Tensor:
    """A clip's real encoder frames, [1, 320, 1, real_frame_count], from chunks that take OVERLAP_FRAME_COUNT frames of
    the past again.

    channels_first_audio_frames: float32 [1, 80, 1, 5 ms frame count], the clip then zeros, or ending with the clip.
    real_frame_count:            how many encoder frames HF makes from the clip, from count_real_encoder_frames.
    """
    kept_frames = []
    for chunk in plan_chunks(real_frame_count, OVERLAP_FRAME_COUNT):
        encoder_frames = encoder(
            take_audio_frames(channels_first_audio_frames, chunk.first_frame),
            make_key_mask(real_frame_count - chunk.first_frame),
        )
        kept_frames.append(chunk.kept_part(encoder_frames))
    return torch.cat(kept_frames, dim=3)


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


class CachedChunkEncoder(nn.Module):
    """OverlappingChunkEncoder with a cache in place of the overlap: it takes the past's keys, values and
    convolution inputs in and gives the next chunk's out. It computes only the 16 lookahead frames twice.
    encode_with_cache joins the chunks."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
        hugging_face_encoder = model.model.encoder
        sliding_windows = hugging_face_encoder.config.sliding_windows
        check_chunk_constants(sliding_windows)
        self.front = EncoderFront4(hugging_face_encoder.embedder)
        self.layers = nn.ModuleList(EncoderLayer4(layer) for layer in hugging_face_encoder.layers)
        self.final_norm = ChannelLayerNorm(hugging_face_encoder.final_norm)
        self.window_masks = WindowMasks(sliding_windows, past_key_frame_count=PAST_FRAMES_PER_LAYER)

    def forward(
        self,
        channels_first_audio_frames: torch.Tensor,
        key_mask: torch.Tensor,
        first_convolution_inputs: torch.Tensor,
        second_convolution_inputs: torch.Tensor,
        past_keys: torch.Tensor,
        past_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        channels_first_audio_frames: float32 [1, 80, 1, 1024], the chunk's 5 ms frames, then zeros past the clip.
        key_mask:                    float32 [1, 272, 1, 1], from make_key_mask: the 16 past frames, then the chunk's.
        The rest is an EncoderState, from make_first_state or the previous chunk.
        Returns encoder_frames:      float32 [1, 320, 1, 256], then the next chunk's EncoderState. The frames are right
        except for the lookahead frames, unless the clip ends in this chunk.
        """
        hidden_states, first_inputs, second_inputs = self.front(
            channels_first_audio_frames, first_convolution_inputs, second_convolution_inputs
        )
        keys_per_layer, values_per_layer = [], []
        for layer_index, (layer, attention_mask) in enumerate(
            zip(self.layers, self.window_masks(key_mask), strict=True)
        ):
            hidden_states, keys, values = layer(
                hidden_states,
                attention_mask,
                past_keys[layer_index : layer_index + 1],
                past_values[layer_index : layer_index + 1],
            )
            # The next chunk starts at frame 240, so it needs the frames before that. The last 16 are the lookahead
            # frames, which it computes again.
            keys_per_layer.append(keys[..., FIRST_CACHED_FRAME:NEW_FRAME_COUNT])
            values_per_layer.append(values[..., FIRST_CACHED_FRAME:NEW_FRAME_COUNT])
        encoder_frames = self.final_norm(hidden_states)

        # The convolutions run over 5 ms and 10 ms frames, 4 and 2 per encoder frame.
        first_end, second_end = NEW_FRAME_COUNT * 4, NEW_FRAME_COUNT * 2
        return (
            encoder_frames,
            first_inputs[..., first_end - self.front.first_input_count : first_end],
            second_inputs[..., second_end - self.front.second_input_count : second_end],
            torch.cat(keys_per_layer, dim=0),
            torch.cat(values_per_layer, dim=0),
        )


# The old name, until the code outside this file uses the new one.
Encoder4Cached_V1 = CachedChunkEncoder


def encode_with_cache(
    encoder: CachedChunkEncoder, channels_first_audio_frames: torch.Tensor, real_frame_count: int
) -> torch.Tensor:
    """A clip's real encoder frames, [1, 320, 1, real_frame_count], from chunks that each start where the kept frames of
    the one before ended. The arguments are encode_with_overlap's."""
    state = make_first_state()
    kept_frames = []
    for chunk in plan_chunks(real_frame_count, overlap_frame_count=0):
        chunk_key_mask = make_key_mask(real_frame_count - chunk.first_frame)
        past_is_empty = chunk.first_frame == 0
        past_key_mask = torch.full((1, PAST_FRAMES_PER_LAYER, 1, 1), DISALLOWED_SCORE if past_is_empty else 0.0)
        encoder_frames, *new_state = encoder(
            take_audio_frames(channels_first_audio_frames, chunk.first_frame),
            torch.cat([past_key_mask, chunk_key_mask], dim=1),
            *state,
        )
        state = EncoderState(*new_state)
        kept_frames.append(chunk.kept_part(encoder_frames))
    return torch.cat(kept_frames, dim=3)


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


class EncoderFront4(nn.Module):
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
        # SiLU is converted to Core ML as its tanh form (coreml/conversion.py), like Encoder's.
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


class EncoderLayer4(nn.Module):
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


class Decoder(BaselineDecoder):
    """The same as BaselineDecoder: a stand-in. V1's own decoder is in v1_decoder.py."""


# The old name, until the code outside this file uses the new one.
Decoder_V1 = Decoder

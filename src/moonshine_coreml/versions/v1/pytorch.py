"""Version 1 in PyTorch: its pipelines, then the components they join. What the components are made of is in
pytorch_support.py, and the Core ML side is in coreml.py."""

import numpy
import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration

from moonshine_coreml.reference.encoder_window import (
    REFERENCE_ENCODER_WINDOW,
    lookahead_layer_indices,
    set_encoder_window,
)
from moonshine_coreml.reference.hugging_face_model import (
    END_OF_TRANSCRIPT_TOKEN_ID,
    SAMPLES_PER_FRAME,
    START_OF_TRANSCRIPT_TOKEN_ID,
    max_token_count_for_audio,
)
from moonshine_coreml.versions.v1.pytorch_support import (
    AUDIO_FRAME_COUNT,
    DISALLOWED_SCORE,
    ENCODER_FRAME_COUNT,
    FIRST_CACHED_FRAME,
    MAX_RECORDING_SAMPLE_COUNT,
    MAX_RECORDING_SECONDS,
    NEW_FRAME_COUNT,
    OVERLAP_FRAME_COUNT,
    PAST_FRAMES_PER_LAYER,
    SELF_ATTENTION_STATE_SHAPE,
    ChannelLayerNorm,
    DecoderStep,
    ChunkEncoderFront,
    ChunkEncoderLayer,
    EncoderState,
    PreparedDecoderInputs,
    WindowMasks,
    build_causal_attention_mask,
    build_cross_attention_mask,
    build_window_attention_mask,
    check_chunk_constants,
    make_cross_attention_cache,
    make_first_state,
    make_key_mask,
    make_rotary_tables,
    make_step_inputs,
    plan_chunks,
    prepare_decoder_inputs,
    prepare_encoder_inputs,
    take_audio_frames,
    write_row_and_read_layer,
)

# ---------------------------------------------------------------------------------------------------------------------
# Pipelines: the components joined, audio in and token ids out
# ---------------------------------------------------------------------------------------------------------------------


class WholeRecording:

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
# Components: each is converted to its own Core ML package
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



class Encoder(nn.Module):
    """Normalized 5 ms frames in, encoder frames out: the linear layer, both convolutions, the 6 attention layers and
    the final norm.

    Sets the paper's encoder window on the model it wraps, takes the frame mask from the caller, and runs the
    convolutions without one, all as BaselineEncoder does and for the reasons given there.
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
        self.front = ChunkEncoderFront(hugging_face_encoder.embedder)
        self.layers = nn.ModuleList(ChunkEncoderLayer(layer) for layer in hugging_face_encoder.layers)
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
        self.front = ChunkEncoderFront(hugging_face_encoder.embedder)
        self.layers = nn.ModuleList(ChunkEncoderLayer(layer) for layer in hugging_face_encoder.layers)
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


class Decoder(nn.Module):
    """The baseline's decoder, copied: HF's decoder plus proj_out (the layer that scores every vocabulary token),
    without its cache. V1's own decoders are below."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out

    def forward(
        self, token_ids: torch.Tensor, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        token_ids:          int32   [1, token_count], starting with the start-of-transcript token.
        encoder_frames:     float32 [1, ENCODER_FRAME_COUNT, 320], from Encoder.
        encoder_frame_mask: int32   [1, ENCODER_FRAME_COUNT], the encoder's input mask; frames marked 0 are ignored.
        Returns logits:     float32 [1, vocabulary_size], scores for the token after the last one.
        """
        # Both masks are passed ready-made (4D), which HF uses as-is. Left to build them, HF runs general mask
        # code (packed batches, vmap, mask combinators) that Core ML cannot convert. Same masks, same logits.
        decoder_output = self.decoder(
            input_ids=token_ids,
            attention_mask=build_causal_attention_mask(token_ids.shape[1]),
            # HF's decoder adds its position embedding to these frames in place. Inside generate() that is
            # harmless, because cross-attention reads the frames on the first step only and then uses its
            # cache. We pass the same frames on every call, so the decoder gets a copy to modify.
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=build_cross_attention_mask(encoder_frame_mask.bool()),
            use_cache=False,
        )
        return self.proj_out(decoder_output.last_hidden_state[:, -1])


class ExplicitCacheDecoder(nn.Module):
    """A test instrument: StatefulDecoder with the cache passed in and out. Core ML state holds only float16, so this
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
        """StatefulDecoder's arguments, and the cache, SELF_ATTENTION_STATE_SHAPE each. Returns logits, and the cache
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



class StatefulDecoder(nn.Module):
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


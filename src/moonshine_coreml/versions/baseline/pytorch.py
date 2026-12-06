"""The baseline in PyTorch, stages 2 and 3's encoder and decoder in one file. Its Core ML side is coreml.py.

The simplest correct version. The encoder turns the whole clip, zero-padded to one fixed length, into encoder frames in
a single call per clip. The decoder has no cache: every call, one per token, recomputes from all the tokens so far and
re-reads every encoder frame.

    from moonshine_coreml.versions.baseline.pytorch import BaselineDecoder, BaselineEncoder, prepare_encoder_inputs
    audio_input, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
    encoder_frames = BaselineEncoder(model)(audio_input, encoder_frame_mask)
    logits = BaselineDecoder(model)(token_ids, encoder_frames, encoder_frame_mask)
"""

import numpy
import torch
from torch import nn
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.masking_utils import causal_mask_function
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import sliding_window_mask_function

from moonshine_coreml.reference.encoder_window import (
    REFERENCE_ENCODER_WINDOW,
    lookahead_layer_indices,
    set_encoder_window,
)
from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE, SAMPLES_PER_FRAME, max_token_count_for_audio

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
    """BaselineEncoder's inputs for one clip.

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


class BaselineEncoder(nn.Module):
    """HF's encoder with the paper's window and a fixed input length: audio in, encoder frames out.

    Sets that window on the model it wraps, so anything else run on that model (like generate()) uses it too.

    forward() repeats HF's encoder forward (embedder, layers, final norm: the same modules and weights) with two
    changes, neither of which changes a real frame:
    - The caller says which frames are real (encoder_frame_mask). HF works it out from a per-sample mask inside
      the model; Core ML turns that integer arithmetic into float, and float16 gets it wrong on long clips
      (1749 frames instead of 1748 on 35 s).
    - The embedder runs without a mask. Its mask only zeroes values after the clip ends, and its convolutions
      are causal, so real frames only ever see real audio.
    Real frames are the ones HF makes from the clip unpadded. Counting the padded clip's frames instead marks a
    few extra frames that straddle audio and padding (68 instead of 65 on a 1.3 s clip); the frames before them
    look 4 ahead, so those extras changed the last real frames by up to 2.5.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
        self.encoder = model.model.encoder

    def forward(self, audio_samples: torch.Tensor, encoder_frame_mask: torch.Tensor) -> torch.Tensor:
        """
        audio_samples:      float32 [1, FIXED_AUDIO_SAMPLE_COUNT], 16 kHz, zero-padded at the end.
        encoder_frame_mask: int32   [1, ENCODER_FRAME_COUNT], from prepare_encoder_inputs.
        Returns encoder_frames: float32 [1, ENCODER_FRAME_COUNT, 320], one per 20 ms. Frames past the clip are
        finite but meaningless; the decoder ignores them through the same mask.
        """
        hidden_states, _ = self.encoder.embedder(audio_samples, padding_mask=None)
        real_frame_mask = encoder_frame_mask.bool()
        for layer_index, encoder_layer in enumerate(self.encoder.layers):
            layer_attention_mask = build_window_attention_mask(
                real_frame_mask, self.encoder.config.sliding_windows[layer_index]
            )
            hidden_states = encoder_layer(hidden_states, attention_mask=layer_attention_mask)
        return self.encoder.final_norm(hidden_states)


def build_window_attention_mask(real_frame_mask: torch.Tensor, sliding_window: list[int]) -> torch.Tensor:
    """The mask HF's create_bidirectional_mask makes for one layer: padding frames are hidden, and each frame
    sees only its window of neighbours. bool [1, 1, frame_count, frame_count], True where attention is allowed.

    HF builds it with torch.vmap, which torch.jit.trace cannot record, so conversion fails. This calls the same
    window function on broadcast frame indices instead, as HF's own non-vmap path does.
    """
    frame_indices = torch.arange(real_frame_mask.shape[1])
    in_window = sliding_window_mask_function(sliding_window)(None, None, frame_indices[:, None], frame_indices[None, :])
    return in_window[None, None, :, :] & real_frame_mask[:, None, None, :]


class BaselineDecoder(nn.Module):
    """HF's decoder plus proj_out (the layer that scores every vocabulary token), without its cache."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out

    def forward(
        self, token_ids: torch.Tensor, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        token_ids:          int32   [1, token_count], starting with the start-of-transcript token.
        encoder_frames:     float32 [1, ENCODER_FRAME_COUNT, 320], from BaselineEncoder.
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


def build_causal_attention_mask(token_count: int) -> torch.Tensor:
    """Self-attention: each token sees itself and the tokens before it. bool [1, 1, token_count, token_count]."""
    token_indices = torch.arange(token_count)
    return causal_mask_function(None, None, token_indices[:, None], token_indices[None, :])[None, None, :, :]


def build_cross_attention_mask(real_frame_mask: torch.Tensor) -> torch.Tensor:
    """Cross-attention: every token sees every real encoder frame. bool [1, 1, 1, frame_count], broadcast over tokens."""
    return real_frame_mask[:, None, None, :]

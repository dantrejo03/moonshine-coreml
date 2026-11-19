"""Moonshine split into the two pieces we will convert to Core ML, plus the greedy loop that joins them.

Phase 1 of the conversion, still in plain PyTorch. If Core ML scores worse later, this file has already
been checked against HF, so the conversion is to blame rather than the split.

  EncoderWrapper               audio samples -> encoder frames. Runs once per clip.
  DecoderWrapper               all tokens so far + encoder frames -> logits for the next token. Runs once per token.
  transcribe_with_greedy_loop  what model.generate() does internally, written out. Later rewritten in Swift.

Both wrappers are naive on purpose: no cache, so the decoder recomputes everything on every call.
Checked by check_split_against_hf.py (pieces vs HF) and evaluate_greedy_loop.py (WER vs the reference).

Usage from another script in scripts/:
    from split_moonshine import load_split_moonshine, transcribe_with_greedy_loop
    encoder_wrapper, decoder_wrapper, tokenizer = load_split_moonshine()
    transcribe_with_greedy_loop(encoder_wrapper, decoder_wrapper, tokenizer, audio_samples)
"""

import numpy
import torch
from torch import nn
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import sliding_window_mask_function

from librispeech_evaluation import (
    SAMPLES_PER_FRAME,
    SAMPLE_RATE,
    EncoderWindow,
    load_model_and_tokenizer,
    lookahead_layer_indices,
    max_token_count_for_audio,
    set_encoder_window,
)

# Window B, our reference: 4.34% WER on test-clean (results/window_comparison.log).
REFERENCE_ENCODER_WINDOW = EncoderWindow(frames_before=16, frames_after=4)

# Core ML is simplest and fastest with fixed input shapes, so the encoder always takes this many samples.
# Shorter clips are zero-padded and the mask marks which samples are real. 35 s is the shortest whole
# number of seconds that fits every LibriSpeech test-clean clip (the longest is 34.96 s).
FIXED_AUDIO_SECONDS = 35
FIXED_AUDIO_SAMPLE_COUNT = FIXED_AUDIO_SECONDS * SAMPLE_RATE
assert FIXED_AUDIO_SAMPLE_COUNT % SAMPLES_PER_FRAME == 0

# From the model's generation_config.json. Fixed numbers so the Swift loop can use the same ones.
START_OF_TRANSCRIPT_TOKEN_ID = 1
END_OF_TRANSCRIPT_TOKEN_ID = 2


def count_real_encoder_frames(sample_count: torch.Tensor) -> torch.Tensor:
    """How many encoder frames HF makes from a clip of this many samples, when it gets the clip unpadded.

    The clip is rounded up to whole 5 ms frames, then each of the embedder's two stride-2 convolutions
    halves the count, rounding up.
    """
    frame_count = (sample_count + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
    frame_count = (frame_count - 1) // 2 + 1
    return (frame_count - 1) // 2 + 1


class EncoderWrapper(nn.Module):
    """HF's encoder with window B and a fixed input length: audio in, encoder frames out.

    Sets window B on the model it wraps, so anything else run on that model (like generate()) uses B too.

    forward() repeats HF's encoder forward (embedder, layers, final norm, the same modules and weights) with
    one change: which frames count as real. HF counts a frame as real if any audio under its convolution
    window is real. Unpadded, the clip simply ends; padded, the last few frames straddle audio and padding
    and count as real too (68 instead of 65 on a 1.3 s clip). The frames before them can look 4 frames
    ahead, so those extras changed the last real frames by up to 2.5. Marking exactly the frames HF makes
    without padding gives the same output as the reference, which never padded past a 5 ms frame.
    """

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
        self.encoder = model.model.encoder

    def forward(
        self, audio_samples: torch.Tensor, audio_sample_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        audio_samples:      float [1, FIXED_AUDIO_SAMPLE_COUNT], 16 kHz, zero-padded at the end.
        audio_sample_mask:  int   [1, FIXED_AUDIO_SAMPLE_COUNT], 1 for real samples, 0 for padding.
                            Required: HF only applies the window when it gets a mask.
        Returns
        encoder_frames:     float [1, frame_count, 320], one frame per 20 ms of audio.
        encoder_frame_mask: bool  [1, frame_count], True for frames that came from real audio.
        """
        # The embedder's own frame mask is the "any real audio" one, so it is replaced below.
        hidden_states, _ = self.encoder.embedder(audio_samples, padding_mask=audio_sample_mask)
        real_frame_count = count_real_encoder_frames(audio_sample_mask.sum(dim=-1))
        encoder_frame_mask = torch.arange(hidden_states.shape[1])[None, :] < real_frame_count[:, None]

        for layer_index, encoder_layer in enumerate(self.encoder.layers):
            # Same as HF: padding frames are hidden, and each frame sees only its window (B) of neighbours.
            layer_attention_mask = create_bidirectional_mask(
                config=self.encoder.config,
                inputs_embeds=hidden_states,
                attention_mask=encoder_frame_mask,
                and_mask_function=sliding_window_mask_function(self.encoder.config.sliding_windows[layer_index]),
            )
            hidden_states = encoder_layer(hidden_states, attention_mask=layer_attention_mask)
        return self.encoder.final_norm(hidden_states), encoder_frame_mask


class DecoderWrapper(nn.Module):
    """HF's decoder plus proj_out, without its cache: every call recomputes from all the tokens so far."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out

    def forward(
        self, token_ids: torch.Tensor, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        token_ids:          int   [1, token_count], starting with START_OF_TRANSCRIPT_TOKEN_ID.
        encoder_frames:     float [1, frame_count, 320], from EncoderWrapper.
        encoder_frame_mask: bool  [1, frame_count], from EncoderWrapper; padding frames are ignored.
        Returns logits:     float [1, vocabulary_size], scores for the token after the last one.
        """
        decoder_output = self.decoder(
            input_ids=token_ids,
            # HF's decoder adds its position embedding to these frames in place. Inside generate() that is
            # harmless, because cross-attention reads the frames on the first step only and then uses its
            # cache. We pass the same frames on every call, so the decoder gets a copy to modify.
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask,
            use_cache=False,
        )
        return self.proj_out(decoder_output.last_hidden_state[:, -1])


def load_split_moonshine() -> tuple[EncoderWrapper, DecoderWrapper, AutoTokenizer]:
    model, tokenizer = load_model_and_tokenizer()
    if (model.generation_config.decoder_start_token_id, model.generation_config.eos_token_id) != (
        START_OF_TRANSCRIPT_TOKEN_ID,
        END_OF_TRANSCRIPT_TOKEN_ID,
    ):
        raise ValueError("the model's start/end token IDs differ from the ones hard-coded here")
    return EncoderWrapper(model).eval(), DecoderWrapper(model).eval(), tokenizer


def pad_to_fixed_length(audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds EncoderWrapper's inputs: the audio zero-padded to the fixed length, and its mask."""
    sample_count = len(audio_samples)
    if sample_count > FIXED_AUDIO_SAMPLE_COUNT:
        raise ValueError(f"clip is {sample_count / SAMPLE_RATE:.2f} s; the encoder takes at most {FIXED_AUDIO_SECONDS} s")
    audio_input = torch.zeros(1, FIXED_AUDIO_SAMPLE_COUNT)
    audio_input[0, :sample_count] = torch.from_numpy(audio_samples)
    audio_sample_mask = torch.zeros(1, FIXED_AUDIO_SAMPLE_COUNT, dtype=torch.long)
    audio_sample_mask[0, :sample_count] = 1
    return audio_input, audio_sample_mask


def transcribe_with_greedy_loop(
    encoder_wrapper: EncoderWrapper,
    decoder_wrapper: DecoderWrapper,
    tokenizer: AutoTokenizer,
    audio_samples: numpy.ndarray,
) -> str:
    """Runs the encoder once, then picks the highest-scoring next token until end-of-transcript."""
    # The same cap the reference used. Like generate()'s max_length, it counts the start token.
    max_token_count = max_token_count_for_audio(len(audio_samples))
    with torch.no_grad():
        encoder_frames, encoder_frame_mask = encoder_wrapper(*pad_to_fixed_length(audio_samples))
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits = decoder_wrapper(torch.tensor([token_ids]), encoder_frames, encoder_frame_mask)
            next_token_id = int(logits.argmax(dim=-1))
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
    return tokenizer.decode(token_ids, skip_special_tokens=True)

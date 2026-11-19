"""The naive encoder: audio samples in, encoder frames out. Runs once per clip.

"Naive" means the simplest correct version: the whole clip, padded to one fixed length, in a single call.

    from moonshine_coreml.pytorch.encoder import NaiveEncoder, pad_to_fixed_length
    encoder_frames, encoder_frame_mask = NaiveEncoder(model)(*pad_to_fixed_length(audio_samples))
"""

import numpy
import torch
from torch import nn
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import sliding_window_mask_function

from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW, lookahead_layer_indices, set_encoder_window
from moonshine_coreml.hugging_face_model import SAMPLE_RATE, SAMPLES_PER_FRAME

# Core ML is simplest and fastest with fixed input shapes, so the encoder always takes this many samples.
# Shorter clips are zero-padded and the mask marks which samples are real. 35 s is the shortest whole
# number of seconds that fits every LibriSpeech test-clean clip (the longest is 34.96 s).
FIXED_AUDIO_SECONDS = 35
FIXED_AUDIO_SAMPLE_COUNT = FIXED_AUDIO_SECONDS * SAMPLE_RATE
assert FIXED_AUDIO_SAMPLE_COUNT % SAMPLES_PER_FRAME == 0


def pad_to_fixed_length(audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds NaiveEncoder's inputs: the audio zero-padded to the fixed length, and its mask."""
    sample_count = len(audio_samples)
    if sample_count > FIXED_AUDIO_SAMPLE_COUNT:
        raise ValueError(f"clip is {sample_count / SAMPLE_RATE:.2f} s; the encoder takes at most {FIXED_AUDIO_SECONDS} s")
    audio_input = torch.zeros(1, FIXED_AUDIO_SAMPLE_COUNT)
    audio_input[0, :sample_count] = torch.from_numpy(audio_samples)
    audio_sample_mask = torch.zeros(1, FIXED_AUDIO_SAMPLE_COUNT, dtype=torch.long)
    audio_sample_mask[0, :sample_count] = 1
    return audio_input, audio_sample_mask


def count_real_encoder_frames(sample_count: torch.Tensor) -> torch.Tensor:
    """How many encoder frames HF makes from a clip of this many samples, when it gets the clip unpadded.

    The clip is rounded up to whole 5 ms frames, then each of the embedder's two stride-2 convolutions
    halves the count, rounding up.
    """
    frame_count = (sample_count + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
    frame_count = (frame_count - 1) // 2 + 1
    return (frame_count - 1) // 2 + 1


class NaiveEncoder(nn.Module):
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

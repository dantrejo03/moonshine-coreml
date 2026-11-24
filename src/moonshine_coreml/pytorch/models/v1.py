"""Version 1: the baseline model split into an embedder, an encoder and a decoder.

Embedder_V1 is the audio preparation: 5 ms frames, normalized, then asinh. Encoder_V1 is the rest of BaselineEncoder:
the linear layer, the two convolutions and the attention layers. Together they give BaselineEncoder's encoder frames.

HF's own embedder module covers more than Embedder_V1: its linear layer and convolutions are in Encoder_V1 here.

    from moonshine_coreml.pytorch.models.baseline import prepare_encoder_inputs
    from moonshine_coreml.pytorch.models.v1 import Decoder_V1, Embedder_V1, Encoder_V1
    audio_input, encoder_frame_mask = prepare_encoder_inputs(audio_samples)
    normalized_audio_frames = Embedder_V1(model)(audio_input)
    encoder_frames = Encoder_V1(model)(normalized_audio_frames, encoder_frame_mask)
    logits = Decoder_V1(model)(token_ids, encoder_frames, encoder_frame_mask)
"""

import torch
from torch import nn
from torch.nn import functional
from transformers import MoonshineStreamingForConditionalGeneration

from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW, lookahead_layer_indices, set_encoder_window
from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.pytorch.models.baseline import (
    FIXED_AUDIO_SAMPLE_COUNT,
    BaselineDecoder,
    build_window_attention_mask,
)

AUDIO_FRAME_COUNT = FIXED_AUDIO_SAMPLE_COUNT // SAMPLES_PER_FRAME


class Embedder_V1(nn.Module):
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


class Encoder_V1(nn.Module):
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
        normalized_audio_frames: float32 [1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME], from Embedder_V1.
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


class Decoder_V1(BaselineDecoder):
    """The same as BaselineDecoder, for now."""

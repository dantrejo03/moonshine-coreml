"""The baseline decoder: all tokens so far + encoder frames in, scores for the next token out. Runs once per token.

The simplest correct version: no cache. Every call recomputes from all the tokens so far and re-reads every
encoder frame.

    from moonshine_coreml.pytorch.decoder import BaselineDecoder
    logits = BaselineDecoder(model)(token_ids, encoder_frames, encoder_frame_mask)
"""

import torch
from torch import nn
from transformers import MoonshineStreamingForConditionalGeneration
from transformers.masking_utils import causal_mask_function

from moonshine_coreml.reference.hugging_face_model import max_token_count_for_audio
from moonshine_coreml.pytorch.encoder import FIXED_AUDIO_SAMPLE_COUNT

# The longest transcript allowed for the fixed 35 s encoder input, start token included.
MAX_DECODER_TOKEN_COUNT = max_token_count_for_audio(FIXED_AUDIO_SAMPLE_COUNT)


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

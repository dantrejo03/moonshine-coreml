"""The naive decoder: all tokens so far + encoder frames in, logits for the next token out. Runs once per token.

"Naive" means no cache: every call recomputes from all the tokens so far, and re-reads all the encoder frames.

    from moonshine_coreml.pytorch.decoder import NaiveDecoder
    logits = NaiveDecoder(model)(token_ids, encoder_frames, encoder_frame_mask)
"""

import torch
from torch import nn
from transformers import MoonshineStreamingForConditionalGeneration


class NaiveDecoder(nn.Module):
    """HF's decoder plus proj_out, without its cache."""

    def __init__(self, model: MoonshineStreamingForConditionalGeneration):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out

    def forward(
        self, token_ids: torch.Tensor, encoder_frames: torch.Tensor, encoder_frame_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        token_ids:          int   [1, token_count], starting with the start-of-transcript token.
        encoder_frames:     float [1, frame_count, 320], from NaiveEncoder.
        encoder_frame_mask: bool  [1, frame_count], from NaiveEncoder; padding frames are ignored.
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

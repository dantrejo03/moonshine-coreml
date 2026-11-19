"""The naive pipeline: the encoder once, then the decoder once per token, choosing the top token each time.

This is what model.generate() does internally, written out. It is also the loop later rewritten in Swift.

    from moonshine_coreml.pytorch.pipeline import load_naive_pytorch_pipeline, transcribe_with_greedy_loop
    encoder, decoder, tokenizer = load_naive_pytorch_pipeline()
    transcribe_with_greedy_loop(encoder, decoder, tokenizer, audio_samples)
"""

import numpy
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml.hugging_face_model import load_model_and_tokenizer, max_token_count_for_audio
from moonshine_coreml.pytorch.decoder import NaiveDecoder
from moonshine_coreml.pytorch.encoder import NaiveEncoder, pad_to_fixed_length

# From the model's generation_config.json. Fixed numbers so the Swift loop can use the same ones.
START_OF_TRANSCRIPT_TOKEN_ID = 1
END_OF_TRANSCRIPT_TOKEN_ID = 2


def build_naive_pytorch_pipeline(
    model: MoonshineStreamingForConditionalGeneration,
) -> tuple[NaiveEncoder, NaiveDecoder]:
    """Wraps an already-loaded model. NaiveEncoder sets window B on it."""
    if (model.generation_config.decoder_start_token_id, model.generation_config.eos_token_id) != (
        START_OF_TRANSCRIPT_TOKEN_ID,
        END_OF_TRANSCRIPT_TOKEN_ID,
    ):
        raise ValueError("the model's start/end token IDs differ from the ones hard-coded here")
    return NaiveEncoder(model).eval(), NaiveDecoder(model).eval()


def load_naive_pytorch_pipeline() -> tuple[NaiveEncoder, NaiveDecoder, AutoTokenizer]:
    model, tokenizer = load_model_and_tokenizer()
    return *build_naive_pytorch_pipeline(model), tokenizer


def transcribe_with_greedy_loop(
    encoder: NaiveEncoder,
    decoder: NaiveDecoder,
    tokenizer: AutoTokenizer,
    audio_samples: numpy.ndarray,
) -> str:
    """Runs the encoder once, then picks the highest-scoring next token until end-of-transcript."""
    # The same cap the reference used. Like generate()'s max_length, it counts the start token.
    max_token_count = max_token_count_for_audio(len(audio_samples))
    with torch.no_grad():
        encoder_frames, encoder_frame_mask = encoder(*pad_to_fixed_length(audio_samples))
        token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
        while len(token_ids) < max_token_count:
            logits = decoder(torch.tensor([token_ids]), encoder_frames, encoder_frame_mask)
            next_token_id = int(logits.argmax(dim=-1))
            token_ids.append(next_token_id)
            if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
                break
    return tokenizer.decode(token_ids, skip_special_tokens=True)

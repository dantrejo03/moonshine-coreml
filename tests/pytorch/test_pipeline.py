"""Integration test: the naive PyTorch pipeline transcribes exactly like HF's generate() with window B.

The pieces are checked one by one in test_encoder.py and test_decoder.py; this checks them joined by our
own greedy loop, transcript for transcript. scripts/evaluate_greedy_loop.py measures WER on more clips.
"""

import pytest

from moonshine_coreml.hugging_face_model import transcribe_with_generate
from moonshine_coreml.pytorch.pipeline import transcribe_with_greedy_loop


@pytest.mark.integration
def test_transcript_matches_generate(
    reference_model_and_tokenizer, naive_pytorch_encoder_and_decoder, integration_test_audio_samples
):
    model, tokenizer = reference_model_and_tokenizer
    naive_encoder, naive_decoder = naive_pytorch_encoder_and_decoder
    assert transcribe_with_greedy_loop(
        naive_encoder, naive_decoder, tokenizer, integration_test_audio_samples
    ) == transcribe_with_generate(model, tokenizer, integration_test_audio_samples)

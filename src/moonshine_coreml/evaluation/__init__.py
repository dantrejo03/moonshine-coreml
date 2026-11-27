"""Measuring a transcriber: word error rate (WER) on LibriSpeech test-clean, Whisper's text normalizer, and cosine
similarity per encoder frame or decoder step.

For now these are copies of evaluation.py, text_normalization.py and comparison.py. This folder hides evaluation.py,
since both are imported as moonshine_coreml.evaluation, so the line below passes the copy's names through until
imports say moonshine_coreml.evaluation.evaluation. The copy imports the original encoder_window.py and
hugging_face_model.py until then, so a caller can't mix two copies of EncoderWindow."""

from moonshine_coreml.evaluation.evaluation import *  # noqa: F403

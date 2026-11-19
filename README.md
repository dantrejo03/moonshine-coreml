# moonshine-coreml

Converting [Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) speech
recognition to Core ML, to run on Apple Watch (watchOS 11+, Series 9 and later, Neural Engine).

The approach is naive first: convert the simplest correct version, measure the Core ML models to see
where the time goes, and add each optimization only when a measurement shows the need for it. Every
version goes through the same loop: build in PyTorch, unit and integration tests, convert, the same tests
against Core ML, then performance measurements. The full process is in [CLAUDE.md](CLAUDE.md).

## Setup

Needs macOS and Python 3.11.

```sh
./setup.sh                                         # virtualenv, pinned packages, this package, model weights
.venv/bin/python scripts/download_librispeech.py   # LibriSpeech test-clean into data/ (about 350 MB)
.venv/bin/python -m pytest -m "not integration"    # unit tests, about 15 s
.venv/bin/python -m pytest                         # unit and integration tests, about 1 min
```

## Layout

```
src/moonshine_coreml/        importable code
  hugging_face_model.py      pinned model, loading it, HF's generate() reference
  encoder_window.py          encoder attention window settings, including the reference window B
  librispeech.py             downloading and loading LibriSpeech test-clean
  text_normalization.py      Whisper's normalizer, applied before counting word errors
  evaluation.py              word error rate (WER) for any transcribe function
  pytorch/                   the pieces we convert: encoder.py, decoder.py, and pipeline.py (the greedy loop)
tests/pytorch/               unit tests per piece, integration test of the pipeline, against HF
scripts/                     entry points, run from the top of the repo with .venv/bin/python
results/                     logs and summaries we keep (per-clip transcripts are regenerated, not committed)
data/                        downloaded test audio (not committed)
```

## Progress

Each script's and test's docstring says what it checks and how long it takes.

| Step | Checked by | Result |
| --- | --- | --- |
| Pick the reference encoder window | `compare_window_variants.py`, `sweep_encoder_windows.py` | Window B (16 frames before, 4 after): 4.34% WER on test-clean, against 4.49% published |
| Naive encoder and decoder, in PyTorch | `tests/pytorch/test_encoder.py`, `test_decoder.py` | Frames and logits match HF to float32 rounding; same next token at every step |
| Naive pipeline (greedy loop in place of `generate()`) | `tests/pytorch/test_pipeline.py`, `scripts/evaluate_greedy_loop.py` | Transcripts identical to the reference on 262/262 clips |
| Convert the encoder and decoder to Core ML | | |
| Same unit and integration tests against the Core ML models | | |
| Measure the Core ML models: step time, compute units, memory | | |

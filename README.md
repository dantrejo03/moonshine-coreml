# moonshine-coreml

Converting [Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) speech
recognition to Core ML, to run on Apple Watch (watchOS 11+, Series 9 and later, Neural Engine).

The approach is naive first: convert the simplest correct version, measure where the time goes, and add
each optimization only when a measurement shows the need for it.

## Setup

Needs macOS and Python 3.11.

```sh
./setup.sh                                   # virtualenv, pinned packages, this package, model weights
.venv/bin/python scripts/download_librispeech.py   # LibriSpeech test-clean into data/ (about 350 MB)
```

## Layout

```
src/moonshine_coreml/        importable code
  hugging_face_model.py      pinned model, loading it, HF's generate() reference
  encoder_window.py          encoder attention window settings, including the reference window B
  librispeech.py             downloading and loading LibriSpeech test-clean
  text_normalization.py      Whisper's normalizer, applied before counting word errors
  evaluation.py              word error rate (WER) for any transcribe function
  split_model.py             encoder and decoder wrappers and the greedy loop: the pieces we convert
scripts/                     entry points, run from the top of the repo with .venv/bin/python
results/                     logs and summaries we keep (per-clip transcripts are regenerated, not committed)
data/                        downloaded test audio (not committed)
```

## Progress

Each script's docstring says what it checks and how long it takes.

| Step | Script | Result |
| --- | --- | --- |
| Pick the reference encoder window | `compare_window_variants.py`, `sweep_encoder_windows.py` | Window B (16 frames before, 4 after): 4.34% WER on test-clean, against 4.49% published |
| Split into encoder and decoder, in PyTorch | `check_split_against_hf.py` | Frames and logits match HF to float32 rounding; same next token on 640/640 steps |
| Greedy loop in place of `generate()` | `evaluate_greedy_loop.py` | Transcripts identical to the reference on 262/262 clips |
| Convert the encoder and decoder to Core ML | | |
| Greedy loop over the Core ML models | | |
| Measure step time against token count and audio length | | |

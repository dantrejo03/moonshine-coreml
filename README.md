# moonshine-coreml

Running [Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) speech
recognition efficiently on Apple Watch: watchOS 11+, Series 9 and later, on the Neural Engine.

The plan is to build an **Apple-native baseline** first: the model split into an encoder and a decoder, converted
to Core ML with coremltools, and proven accurate against the original. Optimizations come after, measured on
the Core ML models themselves, so every measurement is about the environment that ships.

## Stages

| # | Stage | Status | Where |
| --- | --- | --- | --- |
| 1 | Encoder and decoder as separate PyTorch modules | done | `src/moonshine_coreml/pytorch/` |
| 2 | Each module proven against HF on its own | done: 311 tests pass | `tests/pytorch/` |
| 3 | Convert both to Core ML | done: 4 packages written | `src/moonshine_coreml/coreml/conversion.py`, `scripts/convert_baseline.py` |
| 4 | Test each Core ML model's accuracy on its own | done: float32 matches to 4e-5; 5 known float16 failures (below) | `tests/coreml/test_encoder.py`, `tests/coreml/test_decoder.py` |
| 5 | Join the Core ML models into a pipeline that mimics HF's `generate()`, and test its accuracy | done: float32 gives `generate()`'s exact tokens on all 61 signals; float16 WER 4.36% on test-clean (HF 4.34%) | `src/moonshine_coreml/coreml/pipeline.py`, `tests/coreml/test_pipeline.py`, `scripts/evaluate_coreml_baseline.py` |
| 6 | Measure the baseline (speed, compute units, memory, on the Mac then the watch), then optimize | | |

Stage 2 tests each module against HF directly, never the two joined: HF's full model already is the joined
reference. Stage 4 tests each Core ML package against the PyTorch module it was converted from, on identical inputs,
so a difference can only come from conversion or precision. Stage 5 tests the joined Core ML pipeline against HF's
full model only, never against other code we wrote.

## Setup and commands

Needs macOS and Python 3.11.

```sh
./setup.sh                                         # virtualenv, pinned packages, this package, model weights
.venv/bin/python scripts/download_librispeech.py   # LibriSpeech test-clean into data/ (about 350 MB)
.venv/bin/python -m pytest tests/pytorch           # stage 2 tests, about 70 s
.venv/bin/python scripts/convert_baseline.py       # stage 3, writes models/baseline/, about 1 min
.venv/bin/python -m pytest tests/coreml -s         # stages 4 and 5 tests, about 3.5 min; -s prints the numbers
.venv/bin/python scripts/evaluate_coreml_baseline.py | tee results/coreml_baseline.log   # stage 5 full run
```

## Layout

```
src/moonshine_coreml/        the Python package (Swift will go in apple/ when that stage starts)
  hugging_face_model.py      the pinned HF model, its generate() reference, token ids
  encoder_window.py          encoder attention window settings, including the reference window B
  librispeech.py             downloading and loading LibriSpeech test-clean
  text_normalization.py      Whisper's normalizer, applied before counting word errors
  evaluation.py              word error rate (WER) for any transcribe function; comparing two runs' transcripts
  comparison.py              cosine similarity per encoder frame or per decoder step
  pytorch/encoder.py         BaselineEncoder: 35 s of audio + frame mask in, encoder frames out
  pytorch/decoder.py         BaselineDecoder: tokens so far + encoder frames in, next-token scores out
  coreml/conversion.py       converts both, with the coremltools op fixes
  coreml/prediction.py       loads the packages (float32 on the CPU, float16 on CPU + Neural Engine) and runs them
  coreml/pipeline.py         CoreMLTranscriber: both packages joined with generate()'s greedy loop
tests/pytorch/               stage 2: test_encoder.py and test_decoder.py, each against HF
tests/coreml/                stages 4 and 5: each package against its PyTorch module; the pipeline against HF
scripts/                     entry points; run from the top of the repo with .venv/bin/python
models/baseline/             converted packages (not committed): {encoder,decoder}_{float16,float32}.mlpackage
results/                     logs and summaries: the encoder window study, the Core ML baseline's full run
data/                        downloaded test audio (not committed)
```

## Settled decisions

- **Reference: HF with encoder window B** (16 frames before, 4 after): 4.34% WER on test-clean, against 4.49%
  published (`scripts/compare_window_variants.py`, `scripts/sweep_encoder_windows.py`, `results/`).
  Use the sdpa backend and always pass an attention mask, or HF ignores the window entirely.
- **The encoder takes a fixed 35 s input**, zero-padded: the longest test-clean clip is 34.96 s, and Core ML
  is simplest with fixed shapes.
- **The caller computes the encoder frame mask** (`prepare_encoder_inputs`) and passes it to both models.
  Inside the model, coremltools turned that integer arithmetic into float, and float16 miscounted long clips.
  The embedder runs without a mask, which changes no real frame: its convolutions are causal.
- **Masks are built with plain tensor operations**, not HF's mask builders, which use `torch.vmap` and other
  code that tracing or coremltools can't handle. The tests check each mask is identical to HF's.
- **coremltools op fixes** (`coreml/conversion.py`): `asinh` (9.0 emits a Core ML op that doesn't exist),
  `|` on bools (not translated), and SiLU as `(x/2)·(1 + tanh(x/2))` (Core ML's built-in is inaccurate near 0
  in float16).
- **float16 ships; float32 is a test instrument.** The Neural Engine only computes in float16. A float32 package
  on the Mac's CPU shows whether the conversion itself is right, so float16 differences can be read as
  precision loss.
- **Pinned together:** coremltools 9.0 with torch 2.7.0 (the newest torch it was tested with), and numpy 2.3.5
  (coremltools 9.0 calls `int()` on one-element arrays, an error from numpy 2.4).
- **Core ML bars stay strict, even with known failures.** float32 (CPU only) is held to 1e-3, like stage 2. float16
  (CPU + Neural Engine) must reach cosine 0.999 on every single encoder frame and decoder step, pick the same token at
  every step, and give `generate()`'s exact tokens when joined. A loose bar let the SiLU bug through; known failures
  that are explained are cheaper than a missed real one.
- **Known float16 failures** (6 of the Core ML tests):
  - 5 clips miss the encoder's per-frame bar, the worst at 0.995 (1.68 s into 3570-5695-0007). Each is a single
    frame, at the moment speech stops. The error is tiny after the embedder and builds through layers 3-5.
    PyTorch's own float16 is worst on the same frame in 4 of the 5 clips, so these are spots where float16 itself is
    fragile. Core ML's float16 error is about 1.6-1.9 times PyTorch's, at these frames and at typical ones alike.
  - The pipeline parts from `generate()` on the 35 s clip 4507-16021-0047 at its last token: HF ends the transcript,
    Core ML picks another word. HF scored the two 0.010 apart, and its transcript is already repeating itself.
  - The full float16 run (`results/coreml_baseline.log`) matches HF's text on 2562 of 2620 clips. Of the 58 that
    differ, 23 differ only in punctuation or capitals. Of the 35 whose words differ, Core ML is better on 12, worse on
    15 and even on 8: 9 more word errors in 53,027. The worst is 4446-2271-0004, where "Do you know" becomes "Dino"
    twice (2 errors become 8).
  - A later option: keep some operations in float32, which moves them to the CPU, since the Neural Engine computes
    only in float16. It's weighed against the cost of handing data between the two, measured on the watch.

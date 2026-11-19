# moonshine-coreml

Converting Moonshine Streaming Tiny to Core ML for Apple Watch (watchOS 11+, Series 9+, Neural Engine).
The goal is to understand why each efficiency exists, from our own Core ML measurements, and to end up
with a design that suits the watch. That design may differ from HF's.

## Process

Every version of a piece goes through the same loop: the naive version first, then each redesign.

1. **Build it in PyTorch** (`src/moonshine_coreml/pytorch/`). Wrap HF's modules; rewrite only what has to change.
2. **Unit test each piece** against the tier above (`tests/pytorch/test_<piece>.py`).
3. **Integration test the joined pipeline** (`tests/pytorch/test_pipeline.py`, marked `integration`).
4. **Convert** (`src/moonshine_coreml/coreml/`, run by `scripts/convert_*.py`, output to `models/<design>/`).
5. **Unit, then integration, test the Core ML models** against the PyTorch tier (`tests/coreml/`), in two passes:
   - float32 on CPU only, which should match PyTorch to rounding. A failure here is a conversion bug.
   - the deployment settings (float16, Neural Engine). Judge these by next-token agreement and transcripts,
     not tight numeric tolerances. A failure here is precision loss, not a conversion bug.
6. **Measure the Core ML models.** Iterate on the Mac and confirm on the watch. Put the naive models on the
   watch early: whether they fit and load at all is itself a finding. Use the same benchmarks every time,
   logged under `results/benchmarks/`, so every change has a before and an after:
   - encoder time against audio length
   - decoder step time against token count
   - which compute unit each op runs on (Xcode performance report, `MLComputePlan`)
   - load and compile time, and peak memory (on the watch)
7. **Explain the bottleneck from the numbers, change one thing**, and send the changed piece back through 1–6.

### Optimization ideas are hypotheses

Known ideas are a starting point, not a plan. Build one only once a measurement shows its symptom, and
then ask how to get the same effect with what Core ML and the watch offer.

| Idea | Symptom to look for in the Core ML runs |
| --- | --- |
| Self-attention cache (keys and values of earlier tokens) | Decoder step time grows with token count |
| Cross-attention keys and values computed once per clip | Decoder step time is large even at the first token and grows with audio length |
| Smaller or chunked (streaming) encoder input | Encoder time and memory are the same for a 2 s clip as for a 35 s one |
| float16 and quantization | Ops off the Neural Engine, or a model too big for the watch's memory |

On watchOS 11, Core ML stateful models can hold a cache inside the model, so they're one option for a cache.

### Correctness chain

HF `generate()` with window B → naive PyTorch → naive Core ML → each later design.
Each tier is tested against the tier directly above it, so a failure points at one step.

## Layout

```
src/moonshine_coreml/        library code: no argument parsing and no printing
  hugging_face_model.py      pinned model, loading it, the generate() reference
  encoder_window.py          window settings; REFERENCE_ENCODER_WINDOW is window B
  librispeech.py             test-clean download, clip loading, clip selection
  text_normalization.py      Whisper normalizer, applied before counting word errors
  evaluation.py              WER for any transcribe function
  pytorch/                   the pieces we convert: encoder.py, decoder.py, pipeline.py
  coreml/                    conversion and the same pipeline over Core ML models (added at conversion)
tests/                       pass/fail correctness on small clip sets; shared fixtures in conftest.py
  pytorch/                   test_encoder.py and test_decoder.py (unit), test_pipeline.py (integration)
  coreml/                    the same names, each compared with the PyTorch tier (added at conversion)
scripts/                     entry points only: downloads, experiments, evaluations, conversion, benchmarks
models/                      converted .mlpackage files, gitignored, one folder per design (models/naive/...)
results/                     logs and summaries we keep; per-clip .jsonl files are regenerated and not committed
apple/                       Xcode project: watch app and a Mac profiling target (added when Swift starts)
```

- A redesign is a new class beside the naive one in the same module (a cached decoder goes in
  `pytorch/decoder.py`), with its own tests. Don't copy whole folders.
- Tests assert on a few clips. Scripts measure on larger sets and write logs to `results/`.
- Don't create a folder before its stage starts.

## Commands

```sh
./setup.sh                                       # venv, pinned packages, editable install, model weights
.venv/bin/python scripts/download_librispeech.py # test-clean into data/
.venv/bin/python -m pytest -m "not integration"  # unit tests, about 15 s
.venv/bin/python -m pytest                       # adds integration, about 1 min more
.venv/bin/python scripts/evaluate_greedy_loop.py # WER on every 10th clip, against the reference
```

## Settled decisions

- **The reference is window B** (16 frames before, 4 after): 4.34% WER on test-clean.
  - Use the sdpa backend, and always pass an attention mask, or HF skips the window entirely.
  - Reference transcripts are in `results/window_comparison/before=16_after=4.jsonl`.
- **The naive encoder takes a fixed 35 s input** (the longest test-clean clip is 34.96 s).
  - It marks exactly the frames HF makes for the clip unpadded (see `NaiveEncoder`).
- **coremltools 9.0 with torch 2.7.0**, pinned together. Newer torch is untested by coremltools.

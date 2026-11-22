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
| 5 | Join the Core ML models into a pipeline that mimics HF's `generate()`, and test its accuracy | done: float32 gives `generate()`'s exact tokens on all 61 signals; float16 WER 4.36% on test-clean (HF 4.34%) | `src/moonshine_coreml/coreml/pipeline.py`, `tests/coreml/test_pipeline.py`, `scripts/evaluate_coreml_pipeline.py` |
| 6 | Measure the baseline on the watch (metrics below), then optimize | baseline measured on a Series 9 in a Release build (below): 0.8 s to 1.6 s from release to text for clips up to 9.6 s, 13.0 s for 35 s; first optimization: stage 7 | `scripts/export_watch_benchmark_clips.py`; the `WristWhisperBenchmark` target in the wrist-whisper repo; `results/watch_baseline.log` |
| 7 | Cross-attention cache: each decoder layer's keys and values for the encoder frames, made once per transcription instead of on every step, as `generate()` does (the self-attention cache comes later) | done. PyTorch: the builder gives HF's cache exactly, and the decoder's logits are identical to BaselineDecoder's at every step of the 5 benchmark clips; 184 tests pass. Core ML: 4 packages written; float32 builder exact, float32 decoder within 4e-5; float16 builder cosine ≥ 0.999998 on every layer and frame, float16 decoder ≥ 0.9997 on every step with the same tokens (the baseline decoder's worst is the same step); 368 tests pass. Pipeline: `generate()`'s exact tokens on all 61 signals at float32 and float16; float16 WER 4.37% on test-clean (baseline 4.36%, HF 4.34%), within noise (below). Watch (below): decoder 3% (1.3 s) to 12% (35 s) faster; release to text 0.84 s to 1.50 s for clips up to 9.6 s (baseline 0.81 to 1.55), 11.5 s for 35 s (13.0); step 1 is 30 ms slower, unexplained; 56 MB more memory while transcribing | `src/moonshine_coreml/pytorch/cross_attention_cache.py`, `tests/pytorch/test_cross_attention_cache.py`, `scripts/convert_cross_attention_cache.py`, `tests/coreml/test_cross_attention_cache_builder.py`, `tests/coreml/test_decoder.py`, `src/moonshine_coreml/coreml/pipeline.py`, `tests/coreml/test_pipeline.py`, `results/coreml_cross_attention_cache.log`, `results/watch_cross_attention_cache.log` |
| 8 | Explain the cross-attention cache's two unexpected costs on the watch, each by a measured cause, then remove what a shippable change can | measured (below). Time: step 1's extra time is the CPU preparing the 13.4 MB cache for the Neural Engine, and in both pipelines only step 1 runs on the Neural Engine; later steps run on the CPU. Memory: the extra is about four copies of the cache that Core ML makes in Neural-Engine-readable buffers (IOSurfaces), plus a fresh pair created and freed every step. Both come from handing the cache to the decoder as an input on every call. The goal as set: time: decoder step 1 takes about 31 ms more than the baseline's, once per transcription (the builder's 17 ms is expected: it is the moved work). Memory: about 56 MB more, 21 MB of it right after load and 36 MB during transcription, against a 13.4 MB cache. Both point at how the cache is handed to the decoder, which the self-attention cache will do on every step, so this comes first. The step pattern after step 1 is rechecked afterwards. Not in scope: the encoder's fixed 35 s input, a design question for later | the `WristWhisperBenchmark` target in the wrist-whisper repo |

Stage 2 tests each module against HF directly, never the two joined: HF's full model already is the joined
reference. Stage 4 tests each Core ML package against the PyTorch module it was converted from, on identical inputs,
so a difference can only come from conversion or precision. Stage 5 tests the joined Core ML pipeline against HF's
full model only, never against other code we wrote.

### Stage 6 metrics

The use case is push-to-talk: the text appears once the recording ends. The watch benchmark measures, on the 5 test
clips spread by length (1.3 s to 35 s; 5 to 166 tokens):
- **Release to text:** audio in memory to final token ids, per clip.
- **Where the time goes:** the encoder call, every decoder step (to see how a step grows with the tokens before it),
  and everything else, split into parts: before the encoder (padding and the mask), between the encoder and the first
  step, and in each step building the inputs, fetching the logits, the first read of a score, scanning for the highest,
  closing the logits' memory, and releasing the step's inputs and outputs. What no part covers is logged as left over.
- **Startup:** model load on the first launch after install (includes compiling for the Neural Engine) and on later
  launches; the first transcription after load compared with later ones.
- **Memory:** footprint after load and after each clip, peak since launch, and what's left before watchOS stops the app.
- **Accuracy on the watch:** token ids identical to HF `generate()`, or the first position where they differ.
- **Run conditions:** 1 warm-up and 5 timed runs per clip (median and range); build configuration, device, watchOS
  version, thermal state, Low Power Mode. A run where the app left the foreground is marked invalid and left out of the medians.

Not measured: battery use, and which processor ran each operation (Instruments' Neural Engine track can, if needed).

### Stage 6 baseline on the watch

Apple Watch Series 9 (Watch7,4), watchOS 26.3, Release build, 2026-11-20. Medians of 5 timed runs, in ms. Every run
was valid and thermal state stayed nominal. Runs varied by a few percent, except one 5.8 s run 7% above its median.
Full log: `results/watch_baseline.log`.

| Clip | Audio | Tokens | Release to text | Encoder | Decoder (steps) | Everything else | Same token ids as HF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 672-122797-0033 | 1.3 s | 5 | 806 | 663 | 141 (4) | 2 | yes |
| 8463-294825-0004 | 3.7 s | 13 | 1,077 | 657 | 415 (12) | 4 | yes |
| 2830-3980-0075 | 5.8 s | 20 | 1,350 | 675 | 669 (19) | 6 | yes |
| 7729-102255-0028 | 9.6 s | 26 | 1,552 | 661 | 885 (25) | 7 | yes |
| 4507-16021-0047 | 35.0 s | 169 | 12,983 | 660 | 12,282 (168) | 38 | parts at position 165 of 166, the same as on the Mac |

- **Encoder:** about 660 ms for every clip, since it always processes 35 s.
- **Decoder step:** 23 ms with 1 token and about 48 ms at step 2. Steps 3 to 30 take about 33 to 40 ms. Step 8 took
  about 30 ms in every clip of this run, but in only 2 of 4 clips of a second run (the gap experiment's no-gap pass,
  below), so it isn't a fixed feature of the model. After that, each step costs about 0.6 ms more per token before it:
  about 45 ms at step 40, 69 at 80, 92 at 120 and 121 at 160. So the decoder's total grows with roughly the square of the
  transcript's length.
- **Everything else:** 2 ms for the 1.3 s clip to 38 ms for the 35 s clip. About 1 ms is before the encoder (2 ms for
  35 s), plus about 0.2 ms per decoder step, almost all of it building the inputs (0.1 ms) and scanning for the highest
  score (0.1 ms). Core ML's own parts outside the two prediction calls (fetching the logits, first reading them,
  releasing the outputs) take 0.01 ms or less per step, and under 0.02 ms per step is left over.
- **Model load:** about 22 s on every launch measured: 22.7 s on launch 2 (encoder 14.4 s, decoder 8.3 s), 22.1 s on
  launch 3, 21.6 s on launch 5.
- **First transcription after load:** 1,103 ms against 806 ms later (encoder 871 against 663).
- **Memory:** 121 MB after load and 129 MB while transcribing; the peak, 150 MB, came during the load. watchOS reported
  about 186 MB more available, so the limit is about 315 MB.
- Core ML printed `Error: Cannot retrieve vector from IRValue format int32` twice during the load. It doesn't appear on
  the Mac, and every output was correct.
- **The first measurement was a Debug build by mistake** (`results/watch_baseline_debug_build.log`). Xcode ran the scheme
  in Debug although its file said Release, and the log didn't yet record the build. Everything else was then about
  29 ms plus 12 ms per step, almost all of it our scan for the highest of 32,768 scores: about 12 ms per step
  unoptimized against 0.1 ms optimized. Its steps 2 and 6 to about 30 were also about 4 ms faster than in Release.
- **The gap experiment** (`results/watch_gap_experiment.log`, launch 6) asked why. Every decoder step was followed by a
  gap, in one full pass over the clips per kind: none; busy, the CPU spinning on the clock for 12 ms, as Debug's slow
  scan kept it busy; and sleep, `Thread.sleep` for 12 ms (it lasted about 14.5 ms).
  - For the 35 s clip, steps 6 to 20 averaged 37.5 ms with no gap, 33.5 busy and 47.4 sleeping (Debug: 31.5). Busy got
    part of Debug's speed-up in steps 6 to 20 but little or none in steps 2 to 5; sleeping made every step from 3 on
    slower, by about 7 ms at steps 3 to 5 growing to 16 ms at steps 31 to 40 (the 9.6 s clip likewise). Step 1, which
    follows the encoder rather than a gap, took about 23 to 25 ms in all three.
  - So the longer the CPU idles between two predictions, the slower the next one. Why isn't observed; the processors
    dropping to a lower clock while idle would fit. It isn't Core ML finishing work after `prediction()` returns: a
    sleeping gap would then have helped as much as a busy one.
  - For measuring, anything run between two steps changes how long the next one takes, so diagnostics stay out of
    timed runs.
  - The no-gap pass doubles as a second Release baseline: release to text 830, 1,074, 1,401, 1,561 and 13,273 ms, 2% to
    4% from the first run.

### Stage 7 cross-attention cache on the watch

The same watch and watchOS, Release build, 2026-11-21, measured as in stage 6. Medians of 5 timed runs, in ms; every
run was valid and thermal state stayed nominal. In brackets, the stage 6 Release baseline from the day before: the
baseline wasn't rerun that day, and its encoder medians were within about 2% of this run's. Full log:
`results/watch_cross_attention_cache.log`.

| Clip | Audio | Tokens | Release to text (baseline) | Encoder | Cache builder | Decoder (baseline) | Everything else | Same token ids as HF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 672-122797-0033 | 1.3 s | 5 | 839 (806) | 681 | 17 | 137 (141) | 2 | yes |
| 8463-294825-0004 | 3.7 s | 13 | 1,063 (1,077) | 673 | 17 | 367 (415) | 4 | yes |
| 2830-3980-0075 | 5.8 s | 20 | 1,290 (1,350) | 675 | 18 | 594 (669) | 6 | yes |
| 7729-102255-0028 | 9.6 s | 26 | 1,502 (1,552) | 672 | 17 | 798 (885) | 8 | yes |
| 4507-16021-0047 | 35.0 s | 169 | 11,490 (12,983) | 673 | 18 | 10,754 (12,282) | 38 | parts at position 165 of 166, as the baseline did on the watch |

- **Overall:** the decoder is 3% faster for the 1.3 s clip and up to 12% for 35 s. Release to text is 4% slower for
  1.3 s, 1% to 4% faster up to 9.6 s, and 11.5% faster for 35 s. Far less than the multiply-adds suggested: the
  projections the cache removes were about 98% of step 1's. Short clips gain little because the one-time costs (the
  builder's 17 ms and step 1's extra 31 ms, less step 2's 17 ms saved) take a few steps of 5 to 11 ms savings to pay
  back: counting the builder and decoder only, the cache pipeline is ahead from step 5 to 7. The 1.3 s clip (4 steps)
  is 13 ms behind on them; the rest of its 33 ms is its encoder, 18 ms slower in this run. A second Release baseline
  run (the gap experiment's no-gap pass, stage 6 notes above) took 830, 1,074, 1,401, 1,561
  and 13,273 ms, so the baseline itself varies 2% to 4% between runs: release to text for clips up to 9.6 s is even
  within that. Step 1 took about 24 ms in both baseline runs. For the 35 s clip, 1,407 of the 1,525 ms saved come from steps 41 to 168 (the slower growth below);
  steps 3 to 40 save 132 ms.
- **Step 1:** about 54 ms against 23 ms on every clip, 30 ms more once per transcription. Unexplained. It is the first
  decoder call to get the builder's keys and values (13.4 MB), so handing them over to the Neural Engine is the first
  suspect.
- **Steps 2 to 40:** step 2 takes about 30 ms against 48. Steps 3 to about 30 are 5 to 11 ms faster, the gap shrinking
  as tokens grow, until step 40 is equal (45 ms). So on the watch, the removed projections cost roughly 5 to 10 ms of a
  30 to 37 ms step; most of a short step is something else.
- **After step 40:** each step costs about 0.51 ms more per earlier token instead of 0.65, so steps 120 to 160 are 16 to
  23 ms faster. Self-attention is still recomputed for every token, so growth was expected to stay; why it is smaller is
  unexplained.
- **Cache builder:** 17 ms, once per transcription.
- **Memory:** 142 MB after load (baseline 121) and 185 MB while transcribing (baseline 129); the peak, 190 MB, came
  while transcribing (baseline: 150 MB, during the load). Of the 56 MB more, 21 MB is there right after load, before
  any cache exists. The rest appears during the first transcription: the footprint grows 43 MB against the baseline's
  7 MB, so 36 MB more, about 2.7 times the cache's 13.4 MB. It stays at 185 MB between clips. Where either part goes
  isn't measured. About 129 MB was left before the limit (baseline 186).
- **Model load:** 24.1 s on launch 7: encoder 15.8 s, cache builder 0.6 s, decoder 7.7 s (baseline about 22 s).
- Core ML printed `Error: Cannot retrieve vector from IRValue format int32` once during the load (twice for the
  baseline).

### Stage 8: where the decoder's time goes, from Instruments

One trace per pipeline on the same watch, 2026-11-21, with Instruments' Core ML template: Neural Engine activity, and
CPU samples with call stacks every 1 ms. The traces are kept outside the repo (`internal/traces/`). Their step times
match the benchmark's (step 1 about 52 against 53 ms, later steps within about 1 ms), so recording didn't change them.
Core ML's own intervals and our log lines came out empty on watchOS; the Neural Engine track names each model, which is
enough to find every transcription and step 1. Medians over the timed runs.

| | Baseline | Cross-attention cache |
| --- | --- | --- |
| Step 1 | 23 ms: 6.4 ms of CPU work, then 15.3 ms on the Neural Engine | 52 ms: about 37 ms of CPU work, then 11 to 14 ms on the Neural Engine |
| Step 1's CPU work | under 2 ms each: Neural Engine driver calls, buffers, copying the inputs | copying the 13.4 MB cache 12.5 ms, converting its format for the Neural Engine 10 ms, creating and freeing buffers 4.5 ms, the rest scattered |
| Each later step (3.7 to 9.6 s clips) | about 37 ms, all decoder math on the CPU | 28 to 30 ms: decoder math on the CPU 16.5 to 19.5 ms, copying the cache 7.5 ms, creating and freeing buffers 3 ms |
| Each later step (35 s clip) | 75 ms of decoder math on the CPU | 53 ms of decoder math on the CPU, plus the same copying |

- **Only step 1 runs on the Neural Engine, in both pipelines.** In every later step the Neural Engine is idle and the
  decoder runs on the CPU, in BNNS (Apple's library of CPU neural network kernels). Step 1's single token is the token
  count the decoder was converted with as its default (`RangeDim(default=1)`); that only this shape gets a Neural Engine
  program is the likely reason, not something the trace shows.
- That explains several stage 6 and 7 puzzles: every step after the first is CPU work, which grows with each earlier
  token and runs slower when the CPU idled before it (the gap experiment).
- **The cache did remove the projections' cost**, about 20 ms of CPU math per step (37 to 17 to 19 ms). Handing the
  13.4 MB float16 cache to the decoder takes much of it back: about 10.5 ms per step on the CPU path (copying it and
  creating buffers for it), and about 27 ms more in step 1, where the Neural Engine needs it copied and converted. The
  baseline's 2.2 MB float32 encoder frames cost about 1 ms to hand over in step 1 and nothing in later steps. Why the
  cache is copied every step and the frames aren't is not known yet: its data type (float16) and how the builder's
  output arrays are held in memory are the candidates.

### Stage 8: where the extra memory is, from Instruments

One Allocations + VM Tracker trace per pipeline (2026-11-22, `internal/traces/stage8_memory_*`), exported with
`scripts/export_instruments_trace.py`. Each holds a VM Tracker snapshot taken at the end of the recording, after about 3
minutes of clips. The two are told apart by the decoder's CPU program (`bnns_program.bnnsir`): 44.84 MiB in the
baseline and 41.44 MiB with the cache, 3.40 MiB less, exactly the projection weights and position embedding the cache
moved out of the decoder. Instruments' own data (about 33 MiB) is left out below.

- **Footprint:** dirty plus compressed memory comes to about 138 MiB for the baseline and 188 MiB with the cache, as in
  the benchmark (129 and 185 MB).
- **The whole difference is IOSurfaces,** memory the Neural Engine can read directly: 81.2 MiB with the cache against
  28.4, so +52.8 MiB. Every other kind of memory differs by a few MiB at most. One array of the cache (keys or values)
  is 6.41 MiB, and the IOSurfaces only the cache pipeline has are copies of it:
  - 2 × 6.42 MiB, the cache as plain float16, made by Core ML's runtime (`E5RT::IOBufferObject`). These are created
    and freed on every step; the live pair is the latest.
  - 2 × 10.27 MiB, the cache with each row of 40 values padded to 64, the Neural Engine's layout, made by
    `CVPixelBufferBacking::performStandardMemoryLayoutAndCopyIOSurfaceCreate` (the baseline gets the same for its
    2.14 MiB encoder frames).
  - 1 × 20.69 MiB from `E5RT::IOBufferObject`, about keys and values together in the padded layout. Compressed by the
    end, so unused for a while. Whether it is the 21 MB already there after load can't be told from an end-of-run
    snapshot.
- **The churn:** over the recording the cache pipeline created and freed about 4,100 IOSurfaces, 17.7 GB in all,
  against about 1,400 and 0.24 GB for the baseline. That is the ~3 ms per step of creating and freeing buffers in the
  time trace.
- **In both pipelines, the largest item is the encoder's attention masks:** six heap blocks of 11.69 MiB
  (`Espresso::kern_alloc_uninitialized`, made as the encoder first runs), the size of a 1,750 × 1,750 float32 array,
  plus two more of that size in the encoder's mapped weights. About 93 MiB of the footprint, identified by size; they
  scale with the fixed 35 s input. A later topic, outside the cache.

## Setup and commands

Needs macOS and Python 3.11.

```sh
./setup.sh                                         # virtualenv, pinned packages, this package, model weights
.venv/bin/python scripts/download_librispeech.py   # LibriSpeech test-clean into data/ (about 350 MB)
.venv/bin/python -m pytest tests/pytorch           # stage 2 tests, about 70 s
.venv/bin/python scripts/convert_baseline.py       # stage 3, writes models/baseline/, about 1 min
.venv/bin/python scripts/convert_cross_attention_cache.py   # stage 7, writes models/cross_attention_cache/, about 20 s
.venv/bin/python -m pytest tests/coreml -s         # stages 4, 5 and 7 tests; -s prints the numbers
.venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline baseline | tee results/coreml_baseline.log   # stage 5 full run
.venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline cross_attention_cache | tee results/coreml_cross_attention_cache.log   # stage 7
.venv/bin/python scripts/export_watch_benchmark_clips.py   # stage 6: the watch benchmark's clips into data/
```

The watch benchmark is the `WristWhisperBenchmark` target in the wrist-whisper repo, which is expected next to this
one (`~/wrist-whisper`). It bundles the float16 packages from `models/baseline/` and `models/cross_attention_cache/`
and the clips from `data/watch_benchmark/` straight from this repo, so rerun the conversion or export here, then
rebuild there. Run it in Release (Product > Scheme > Edit Scheme > Run); the log's first line says which build ran. On
the watch, load one pipeline per launch (baseline or cross-attention cache), so load time and memory are that
pipeline's alone; relaunch to run the other.

## Layout

```
src/moonshine_coreml/        the Python package (the Swift benchmark is in the wrist-whisper repo)
  hugging_face_model.py      the pinned HF model, its generate() reference, token ids
  encoder_window.py          encoder attention window settings, including the reference window B
  librispeech.py             downloading and loading LibriSpeech test-clean
  text_normalization.py      Whisper's normalizer, applied before counting word errors
  evaluation.py              word error rate (WER) for any transcribe function; comparing two runs' transcripts
  comparison.py              cosine similarity per encoder frame or per decoder step
  pytorch/encoder.py         BaselineEncoder: 35 s of audio + frame mask in, encoder frames out
  pytorch/decoder.py         BaselineDecoder: tokens so far + encoder frames in, next-token scores out
  pytorch/cross_attention_cache.py
                             CrossAttentionCacheBuilder: encoder frames in, each decoder layer's keys and values out
                             CrossAttentionCachedDecoder: tokens so far + those keys and values in, next-token scores out
  coreml/conversion.py       converts every PyTorch module, with the coremltools op fixes
  coreml/prediction.py       loads the packages (float32 on the CPU, float16 on CPU + Neural Engine) and runs them
  coreml/pipeline.py         BaselineTranscriber and CrossAttentionCacheTranscriber: each pipeline's packages joined
                             with generate()'s greedy loop
tests/pytorch/               stages 2 and 7: each PyTorch module against HF
tests/coreml/                stages 4, 5 and 7: each package against its PyTorch module; the pipeline against HF
scripts/                     entry points; run from the top of the repo with .venv/bin/python
models/baseline/             converted packages (not committed): {encoder,decoder}_{float16,float32}.mlpackage
models/cross_attention_cache/
                             stage 7's packages (not committed): {cross_attention_cache_builder,
                             cross_attention_cached_decoder}_{float16,float32}.mlpackage; the encoder is the baseline's
results/                     logs and summaries: the encoder window study, each Core ML pipeline's full run, the watch runs
data/                        downloaded test audio and the watch benchmark's exported clips (not committed)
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
  - The stage 7 pipeline (cross-attention cache) at float16 gives `generate()`'s exact tokens on all 61 test signals,
    the 35 s clip included: its last-token near-tie happens to fall HF's way. On all of test-clean
    (`results/coreml_cross_attention_cache.log`) it matches HF's text on 2572 of 2620 clips, and differs from the
    baseline pipeline's text on 34: 13 only in punctuation or capitals; of the 21 whose words differ, the cache is
    better on 5, worse on 10 and even on 6, 6 more word errors in 53,027. That split is within chance (about 30%):
    both are float16, and near-ties fall differently through a different graph.
  - A later option: keep some operations in float32, which moves them to the CPU, since the Neural Engine computes
    only in float16. It's weighed against the cost of handing data between the two, measured on the watch.

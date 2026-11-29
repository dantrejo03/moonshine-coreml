# moonshine-coreml

An experiment in running Moonshine AI's tiny speech recognition model
([Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny)) fully on-device on Apple
Watch. The model was converted to CoreML, and a companion benchmarking watchOS app measured actual speed on-device.

This repo covers the conversion pipeline and the benchmark harness. It measures release to text (from the end of the
recording to the final tokens), memory and accuracy on an Apple Watch Series 9 running on the Neural Engine, for two
versions of the model: the **baseline**, a naive conversion, and **V1**, rebuilt for the watch.

![Release to text by clip length on Apple Watch Series 9: the baseline takes 805 to 1,554 ms for clips of 1.3 to 9.6 s; V1 takes 72 to 354 ms, and 919 ms for 15 s](results/release_to_text_by_clip_length.png)

|                                  | Baseline                   | V1                         |
| -------------------------------- | -------------------------- | -------------------------- |
| Memory while transcribing (peak) | 129 MB (150)               | 24 MB (29)                 |
| Model load                       | 22 s                       | 15 s                       |
| Accuracy (WER)                   | 4.36% (Hugging Face 4.34%) | 4.32% (Hugging Face 4.31%) |
| Longest recording                | 35 s                       | 15 s                       |

## Stages

The stages are history. Stages 1 to 6 built the baseline, which is now `src/moonshine_coreml/versions/baseline/` with
its tests in `tests/{pytorch,coreml}/baseline/`. Stages 7 to 9 are in the `stages-final` tag, and the paths in their
rows and sections are as of that tag. Their test counts are from when they were run.

| #   | Stage                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Where                                                                                                                                                                                                                                                                                                                                                                                                                       |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Encoder and decoder as separate PyTorch modules                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | done                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `src/moonshine_coreml/versions/baseline/pytorch.py`                                                                                                                                                                                                                                                                                                                                                                         |
| 2   | Each module proven against HF on its own                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | done: 311 tests pass                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `tests/pytorch/baseline/`                                                                                                                                                                                                                                                                                                                                                                                                   |
| 3   | Convert both to Core ML                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | done: 4 packages written                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | `src/moonshine_coreml/versions/baseline/coreml.py`, `scripts/convert.py --version baseline`                                                                                                                                                                                                                                                                                                                                 |
| 4   | Test each Core ML model's accuracy on its own                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | done: float32 matches to 4e-5; known float16 failures (below)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `tests/coreml/baseline/test_encoder.py`, `tests/coreml/baseline/test_decoder.py`                                                                                                                                                                                                                                                                                                                                            |
| 5   | Join the Core ML models into a pipeline that mimics HF's `generate()`, and test its accuracy                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | done: float32 gives `generate()`'s exact tokens on all 61 signals; float16 WER 4.36% on test-clean (HF 4.34%)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `BaselineTranscriber` in `src/moonshine_coreml/versions/baseline/coreml.py`, `tests/coreml/baseline/test_pipeline.py`, `scripts/evaluate.py --version baseline`                                                                                                                                                                                                                                                             |
| 6   | Measure the baseline on the watch (metrics below), then optimize                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | baseline measured on a Series 9 in a Release build (below): 0.8 s to 1.6 s from release to text for clips up to 9.6 s, 13.0 s for 35 s; first optimization: stage 7                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | `scripts/export_watch_benchmark_clips.py`; measured with the `WristWhisperBenchmark` target in the wrist-whisper repo; the benchmark is now `swift/MoonshineBenchmark.xcodeproj`; `results/history/watch_baseline.log`, `results/baseline/watch.log`                                                                                                                                                                        |
| 7   | Cross-attention cache: each decoder layer's keys and values for the encoder frames, made once per transcription instead of on every step, as `generate()` does (the self-attention cache comes later)                                                                                                                                                                                                                                                                                                                                                                                                                       | done. PyTorch: the builder gives HF's cache exactly, and the decoder's logits are identical to BaselineDecoder's at every step of the 5 benchmark clips; 184 tests pass. Core ML: 4 packages written; float32 builder exact, float32 decoder within 4e-5; float16 builder cosine ≥ 0.999998 on every layer and frame, float16 decoder ≥ 0.9997 on every step with the same tokens (the baseline decoder's worst is the same step); 368 tests pass. Pipeline: `generate()`'s exact tokens on all 61 signals at float32 and float16; float16 WER 4.37% on test-clean (baseline 4.36%, HF 4.34%), within noise (below). Watch (below): decoder 3% (1.3 s) to 12% (35 s) faster; release to text 0.84 s to 1.50 s for clips up to 9.6 s (baseline 0.81 to 1.55), 11.5 s for 35 s (13.0); step 1 is 30 ms slower, unexplained; 56 MB more memory while transcribing                                                                                                                                                                                                                                                                                        | `src/moonshine_coreml/pytorch/cross_attention_cache.py`, `tests/pytorch/test_cross_attention_cache.py`, `scripts/convert_cross_attention_cache.py`, `tests/coreml/test_cross_attention_cache_builder.py`, `tests/coreml/test_decoder.py`, `src/moonshine_coreml/coreml/pipeline.py`, `tests/coreml/test_pipeline.py`, `results/history/coreml_cross_attention_cache.log`, `results/history/watch_cross_attention_cache.log` |
| 8   | Explain the cross-attention cache's two unexpected costs on the watch, each by a measured cause, then remove what a shippable change can                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | measured (below). Time: step 1's extra time is the CPU preparing the 13.4 MB cache for the Neural Engine, and in both pipelines only step 1 runs on the Neural Engine; later steps run on the CPU. Memory: the extra is about four copies of the cache that Core ML makes in Neural-Engine-readable buffers (IOSurfaces), plus a fresh pair created and freed every step. Both come from handing the cache to the decoder as an input on every call. The goal as set: time: decoder step 1 takes about 31 ms more than the baseline's, once per transcription (the builder's 17 ms is expected: it is the moved work). Memory: about 56 MB more, 21 MB of it right after load and 36 MB during transcription, against a 13.4 MB cache. Both point at how the cache is handed to the decoder, which the self-attention cache will do on every step, so this comes first. The step pattern after step 1 is rechecked afterwards. Not in scope: the encoder's fixed 35 s input, a design question for later                                                                                                                                              | the `WristWhisperBenchmark` target in the wrist-whisper repo                                                                                                                                                                                                                                                                                                                                                                |
| 9   | Self-attention cache and a fixed-size decoder step: one token per call, every shape fixed, so that every step can get a Neural Engine program. Inputs: the token, its position as a one-hot over 227 slots (picking its rotary cos and sin from a float32 table), the self-attention cache (keys and values for 227 slots, 1.7 MB in float16, plus a mask of filled slots), and stage 7's cross cache and frame mask. Outputs: the scores and the token's keys and values; the caller writes them into the token's slot, so the model stays a pure function. No Core ML state yet, to measure fixed shapes apart from state | done. Watch (below): every step runs on the Neural Engine and takes a flat 48 ms, only 12 ms of it there; the rest is mostly handing the caches over. Release to text is 24% faster than stage 7 for 35 s (8.7 s against 11.5) but 6% to 30% slower for the clips up to 9.6 s; 26 MB more memory while transcribing. PyTorch: logits, and the returned keys and values against `generate()`'s own cache, within 1e-3 at every step on all 61 signals (on the 5 benchmark clips, where the margins were measured, logits within 2.7e-5, keys and values within 1.3e-5, and layer 0's keys bit-identical), and every position up to the 227-token cap matches HF's decoder; 123 tests pass. Core ML: 2 packages written; float32 within 4.0e-5 of PyTorch at every step up to the cap; float16 cosine ≥ 0.999984 on every step's logits, keys and values, the same token at every step but one, the 35 s clip's last-token near-tie (below); 123 of 124 tests pass. Pipeline: `generate()`'s exact tokens on all 61 signals at float32 and float16; float16 WER 4.36% on test-clean (stage 7 4.37%, HF 4.34%), matching HF's text on 2592 of 2620 clips | `src/moonshine_coreml/pytorch/self_attention_cache.py`, `tests/pytorch/test_self_attention_cache.py`, `scripts/convert_self_attention_cache.py`, `tests/coreml/test_decoder.py`, `src/moonshine_coreml/coreml/pipeline.py`, `tests/coreml/test_pipeline.py`, `results/history/coreml_self_attention_cache.log`, `results/history/watch_self_attention_cache.log`; the `WristWhisperBenchmark` target's third pipeline       |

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
Full log: `results/history/watch_baseline.log`.

| Clip             | Audio  | Tokens | Release to text | Encoder | Decoder (steps) | Everything else | Same token ids as HF                                 |
| ---------------- | ------ | ------ | --------------- | ------- | --------------- | --------------- | ---------------------------------------------------- |
| 672-122797-0033  | 1.3 s  | 5      | 806             | 663     | 141 (4)         | 2               | yes                                                  |
| 8463-294825-0004 | 3.7 s  | 13     | 1,077           | 657     | 415 (12)        | 4               | yes                                                  |
| 2830-3980-0075   | 5.8 s  | 20     | 1,350           | 675     | 669 (19)        | 6               | yes                                                  |
| 7729-102255-0028 | 9.6 s  | 26     | 1,552           | 661     | 885 (25)        | 7               | yes                                                  |
| 4507-16021-0047  | 35.0 s | 169    | 12,983          | 660     | 12,282 (168)    | 38              | parts at position 165 of 166, the same as on the Mac |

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
- **The first measurement was a Debug build by mistake** (`results/history/watch_baseline_debug_build.log`). Xcode ran
  the scheme in Debug although its file said Release, and the log didn't yet record the build. Everything else was then
  about 29 ms plus 12 ms per step, almost all of it our scan for the highest of 32,768 scores: about 12 ms per step
  unoptimized against 0.1 ms optimized. Its steps 2 and 6 to about 30 were also about 4 ms faster than in Release.
- **The gap experiment** (`results/history/watch_gap_experiment.log`, launch 6) asked why. Every decoder step was
  followed by a gap, in one full pass over the clips per kind: none; busy, the CPU spinning on the clock for 12 ms, as
  Debug's slow scan kept it busy; and sleep, `Thread.sleep` for 12 ms (it lasted about 14.5 ms).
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
`results/history/watch_cross_attention_cache.log`.

| Clip             | Audio  | Tokens | Release to text (baseline) | Encoder | Cache builder | Decoder (baseline) | Everything else | Same token ids as HF                                           |
| ---------------- | ------ | ------ | -------------------------- | ------- | ------------- | ------------------ | --------------- | -------------------------------------------------------------- |
| 672-122797-0033  | 1.3 s  | 5      | 839 (806)                  | 681     | 17            | 137 (141)          | 2               | yes                                                            |
| 8463-294825-0004 | 3.7 s  | 13     | 1,063 (1,077)              | 673     | 17            | 367 (415)          | 4               | yes                                                            |
| 2830-3980-0075   | 5.8 s  | 20     | 1,290 (1,350)              | 675     | 18            | 594 (669)          | 6               | yes                                                            |
| 7729-102255-0028 | 9.6 s  | 26     | 1,502 (1,552)              | 672     | 17            | 798 (885)          | 8               | yes                                                            |
| 4507-16021-0047  | 35.0 s | 169    | 11,490 (12,983)            | 673     | 18            | 10,754 (12,282)    | 38              | parts at position 165 of 166, as the baseline did on the watch |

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

|                                      | Baseline                                                                 | Cross-attention cache                                                                                                                         |
| ------------------------------------ | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Step 1                               | 23 ms: 6.4 ms of CPU work, then 15.3 ms on the Neural Engine             | 52 ms: about 37 ms of CPU work, then 11 to 14 ms on the Neural Engine                                                                         |
| Step 1's CPU work                    | under 2 ms each: Neural Engine driver calls, buffers, copying the inputs | copying the 13.4 MB cache 12.5 ms, converting its format for the Neural Engine 10 ms, creating and freeing buffers 4.5 ms, the rest scattered |
| Each later step (3.7 to 9.6 s clips) | about 37 ms, all decoder math on the CPU                                 | 28 to 30 ms: decoder math on the CPU 16.5 to 19.5 ms, copying the cache 7.5 ms, creating and freeing buffers 3 ms                             |
| Each later step (35 s clip)          | 75 ms of decoder math on the CPU                                         | 53 ms of decoder math on the CPU, plus the same copying                                                                                       |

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

### Stage 9 self-attention cache on the watch

The same watch and watchOS, Release build, log received 2026-11-23, measured as in stages 6 and 7. Medians of 5 timed runs, in ms;
every run was valid and thermal state stayed nominal. In brackets, stage 7's run of 2026-11-21, which wasn't rerun; two
runs of the baseline varied 2% to 4%. Full log: `results/history/watch_self_attention_cache.log`.

| Clip             | Audio  | Tokens | Release to text (stage 7) | Encoder | Cache builder | Decoder (stage 7) | Everything else | Same token ids as HF                                  |
| ---------------- | ------ | ------ | ------------------------- | ------- | ------------- | ----------------- | --------------- | ----------------------------------------------------- |
| 672-122797-0033  | 1.3 s  | 5      | 892 (839)                 | 663     | 18            | 205 (137)         | 4               | yes                                                   |
| 8463-294825-0004 | 3.7 s  | 13     | 1,304 (1,063)             | 674     | 18            | 598 (367)         | 7               | yes                                                   |
| 2830-3980-0075   | 5.8 s  | 20     | 1,671 (1,290)             | 672     | 17            | 972 (594)         | 10              | yes                                                   |
| 7729-102255-0028 | 9.6 s  | 26     | 1,910 (1,502)             | 664     | 17            | 1,216 (798)       | 12              | yes                                                   |
| 4507-16021-0047  | 35.0 s | 166    | 8,690 (11,490)            | 666     | 17            | 7,941 (10,754)    | 66              | yes; stages 6 and 7 part at position 165 on the watch |

- **Steps are flat:** on the 35 s clip, 54.5 ms for step 1, 50 for step 2, then 46 to 50 (median 48.0) to step 165.
  Stage 7's grew from about 25 to 110 ms. Stage 9 is slower per step up to about step 57, and behind in total through
  step 102. (Stage 7 ran 3 more steps on this clip, 0.33 s of the 2.81 s difference in decoder time.)
- **Every step runs on the Neural Engine.** One trace (Core ML template, a separate run,
  `internal/traces/stage9_time_self_attention_cache_pipeline.trace`) has exactly one decoder run on it per step, 1,350 in
  30 transcriptions. Stage 7's trace has 30, its step 1s.
- **Where a step goes, from the trace** (mean over the timed runs' steps from 3 on, about 49 ms): 11.75 ms on the Neural
  Engine and 37.7 ms between one run on it and the next. Of the 37.7: converting the inputs' format on the CPU 19.4 ms,
  CPU samples with no call stack 9.2 ms (unexplained; mostly just before the Neural Engine run), copying inputs and
  creating buffers 1.7 ms, our own code about 0.25 ms, about 4.5 ms with no app thread running, the rest small.
- **Against stage 8's step 1** (the same handover, done once; the same script on both traces gives stage 8's published
  numbers): copying inputs 12.7 to 0.9 ms, buffers 4.4 to 0.8, format conversion 10.0 to 19.4, samples without a stack
  7.2 to 9.2. Why copying fell and conversion rose isn't known. The trace doesn't split the cross cache (13.4 MB, 88% of
  the caches' bytes) from the self cache (1.7 MB).
- **The new keys and values come back padded:** strides [512, 64, 64, 1] for shape [6, 8, 1, 40], so each row of 40 is
  stored in 64. Writing them into the cache takes 0.09 ms per step.
- **Memory:** 156 MB after load (stage 7: 142) and 211 MB while transcribing (185); peak 213 MB, 104 MB left before the
  limit (129). The self-attention cache itself is 1.7 MB, so most of the 26 MB is something else, not measured.
- **Model load:** 22.9 s on launch 19: encoder 14.8 s, cache builder 0.6 s, decoder 7.6 s (stage 7: 24.1 s).

### Stage 9: the IOSurface experiment

Would Core ML skip preparing the caches if they were already in memory the Neural Engine can read? A fourth pipeline in
the benchmark ("self-attention cache in IOSurfaces") uses the same packages and loop, with both caches in IOSurface
memory: the builder writes into two arrays we supply (`outputBackings`, made once at load), and the self cache's arrays
are IOSurfaces too. The app checks that Core ML returned our arrays and that they are in an IOSurface; the log says they
are. Launch 20, against stage 9's launch 19; every run valid, HF's exact tokens on every clip. Log:
`results/history/watch_self_attention_cache_iosurface.log`. No trace was recorded.

| Clip  | Release to text, stage 9 | IOSurfaces |
| ----- | ------------------------ | ---------- |
| 1.3 s | 892                      | 911        |
| 3.7 s | 1,304                    | 1,296      |
| 5.8 s | 1,671                    | 1,603      |
| 9.6 s | 1,910                    | 1,905      |
| 35 s  | 8,690                    | 8,702      |

- **Steps are not faster:** steps 3 to 165 of the 35 s clip average 47.8 ms against 48.0. The 5.8 s clip's 4% is the only
  difference beyond noise, and stage 9's own run of that clip was slow (two runs at 1,710 and 1,765 ms). So the format
  conversion (19.4 ms per step in the trace) very likely still happens, as on the Mac, where a profiler found the same share
  of it with and without IOSurfaces (10.2% of samples). The IOSurfaces' rows were 64 apart in
  memory already, though declared 40 wide; the next experiment declares them 64 wide.
- **Memory is lower:** 178 MB after load, 22 more (our two cross-cache arrays, made at load), but 189 MB while transcribing,
  22 less (stage 9: 211), and 126 MB left before the limit (104). The footprint grows 11 MB from load to transcribing
  against 55 MB. Which copies Core ML stopped making wasn't measured.
- **Cost:** about 2 ms more once per transcription (making the self cache's arrays) and 0.05 ms more per step to write the
  cache.

### Stage 9: the padded cross-attention rows experiment

Does Core ML stop converting the cross-attention cache if its rows are declared 64 wide, the Neural Engine's own layout
(stage 8), instead of 40? An earlier project (`~/moonshine-coreml-conversion`, `step5_decoder/README.md`) measured
this on the same watch, with a 5.9 MB cache: 64-wide rows took the median step from 19.7 to 15.7 ms, and IOSurfaces on
top of them from 15.8 to 12.4.

- **What changed:** the builder pads each row of 40 numbers with zeros to 64 (`PaddedCrossAttentionCacheBuilder`), and the
  decoder cuts each layer's rows back to 40, so the padding is never read: the same scores bit for bit in PyTorch with NaN
  in it. The decoder gains 12 slices (2 per layer), and on the Mac Core ML still plans one Neural Engine block: 461
  operations against 449. Two new packages; the 40-wide ones are unchanged. The cross cache grows from 13.4 to 21.5 MB.
- **The self-attention cache stays 40 wide** (1.7 MB, 12% of the caches' bytes), so one change is measured at a time.
- **On the Mac** (the benchmark's own Swift, 2 rounds, HF's exact tokens on every clip): steps went from about 9.1 to
  7.8 ms. IOSurfaces made no difference at either width. In a profile (`sample`), `PerformDataFormatChange` fell from
  10.8% of the transcription's samples to 0.9%; with IOSurfaces it went from 11.2% to 1.1%.
- **Accuracy is stage 9's:** float32 within 4.0e-5, float16 cosine ≥ 0.999984 on every step, `generate()`'s exact tokens on
  all 61 signals at both precisions, and the same text as the 40-wide pipeline on all 2,620 test-clean clips (WER 4.36%,
  `results/history/coreml_padded_cross_attention.log`).
- **On the watch: no speed-up.** Launches 21 and 22 on 2026-11-23, the benchmark's "padded cross-attention" and "padded
  cross-attention in IOSurfaces" pipelines, measured as before; every run valid, HF's exact tokens on every clip, the
  cross keys logged as [6, 8, 1750, 64]. Log: `results/history/watch_padded_cross_attention.log`. No trace was recorded.

|                                              | 40 wide (launch 19) | 40, IOSurfaces (20) | 64 wide (21)        | 64, IOSurfaces (22) |
| -------------------------------------------- | ------------------- | ------------------- | ------------------- | ------------------- |
| Step, 35 s clip, mean of steps 3 to 165 (ms) | 48.0                | 47.8                | 48.4                | 48.1                |
| Cache builder, 35 s clip (ms)                | 17.4                | 16.8                | 26.8                | 26.7                |
| Release to text, 1.3 / 3.7 / 5.8 s (ms)      | 892 / 1,304 / 1,671 | 911 / 1,296 / 1,603 | 928 / 1,308 / 1,680 | 918 / 1,289 / 1,631 |
| Release to text, 9.6 / 35 s (ms)             | 1,910 / 8,690       | 1,905 / 8,702       | 1,973 / 8,781       | 1,936 / 8,731       |
| Memory after load / while transcribing (MB)  | 156 / 211           | 178 / 189           | 156 / 210           | 178 / 189           |

- **The padding costs about 10 ms once per transcription** (the builder), not explained, and saves nothing. The Mac's
  improvement didn't carry over.
- **The 19.4 ms conversion is probably the self-attention cache's, not the cross cache's.** It had been put down to the
  cross cache because that is 88% of the caches' bytes; nothing showed that. Three things now point the other way:
  - Declaring the cross cache 64 wide made it 1.6 times bigger and steps didn't change, nor did IOSurfaces at either width.
  - In the stage 9 trace, 18.0 of the 19.4 ms are Core ML's element-by-element `ElementwiseOpCast<Float16, Float16>`, and
    none is `memmove`. Stage 8's step 1, with the cross cache alone, was 8.8 ms of `memmove` and 1.2 element by element.
    The earlier project's conversion, which padding removed, was mostly memory copying too: a different conversion.
  - The same element-by-element code converts the 32,768 logits in 0.39 ms, if that is what its `Float16` to `Float32`
    samples are: 12 ns per element. The self cache has 871,680 elements (18.0 ms is 21 ns each), the cross cache 6,720,000
    (2.7 ns each, over 4 times faster than the logits).
    Not proven: the stacks don't name the tensor, and the rates could differ with the layout. A trace of the padded pipeline
    would test it: a conversion of the cross cache would no longer take 18 ms.

### Cached V1 on the watch

The same watch and watchOS, Release build, logs received 2026-11-24, from the app in `swift/` (below): the baseline in
launch 1, cached V1 in launch 2, medians of 5 timed runs, in ms; every run was valid and thermal state stayed nominal.
The app's baseline is within 1.8% of the old app's on every clip, with the same memory and tokens, so the two can be
compared. Logs: `results/baseline/watch.log`, `results/v1/watch_cached.log`.

| Clip   | Release to text: baseline | Cached V1 | Audio to encoder frames: baseline | Cached V1 (encoder calls) | Decoder: baseline | Cached V1 (steps) | Same token ids as HF                               |
| ------ | ------------------------- | --------- | --------------------------------- | ------------------------- | ----------------- | ----------------- | -------------------------------------------------- |
| 1.3 s  | 805                       | 152       | 661                               | 23 (1)                    | 143               | 128 (4)           | yes                                                |
| 3.7 s  | 1,072                     | 460       | 660                               | 23 (1)                    | 410               | 430 (12)          | yes                                                |
| 5.8 s  | 1,326                     | 733       | 658                               | 34 (2)                    | 663               | 697 (19)          | yes                                                |
| 9.6 s  | 1,554                     | 945       | 660                               | 33 (2)                    | 886               | 905 (25)          | yes                                                |
| 35.0 s | 13,053                    | 12,430    | 662                               | 95 (8)                    | 12,353            | 12,297 (168)      | parts at position 165 of 166, as the baseline does |

- **Audio to encoder frames takes 7 to 29 times less:** 624 to 637 ms less on the clips up to 9.6 s, 566 on 35 s. One encoder
  call is 10 ms, and a clip takes one per 240 encoder frames (4.8 s), the last up to 256. The baseline always encodes 35 s.
- **The encoder is no longer the cost.** The decoder is 84% of cached V1's release to text for 1.3 s and 94% to 99% for the
  rest.
- **What's left around the encoder:** the embedder takes 7 to 9 ms for every clip, because it always normalized 35 s. For
  the 1.3 s clip that is nearly the encoder call itself (10.3 ms). Reformatting takes about 2 ms, joining the frames 1 to 3.
  Since this run, the embedder normalizes only the clip's frames: the same output bit for bit (`tests/swift`), and on the
  Mac 0.07 ms against 1.45 for the 1.3 s clip, 0.41 for 9.6 s and the same 1.49 for 35 s. Not yet measured on the watch.
- **The decoder is the same, and so is its time, within what one launch can show.** The two packages hold the same program
  and weights. Three launches of the baseline (stage 6, the gap experiment's no-gap pass, and this one) had decoder medians
  of 141 to 148, 410 to 415, 663 to 720, 884 to 895 and 12,282 to 12,556 ms; cached V1's are 128, 430, 697, 905 and 12,297.
  The 3.7 s clip is 15 ms above that range and the 9.6 s clip 10 ms; the 5.8 s and 35 s clips are inside it. Cached V1 has
  one launch, so it isn't known whether those two would repeat. On the 9.6 s clip its 5 runs fell steadily, 951 to 871 ms.
- **Step 2 is faster, beyond noise:** 28 to 33 ms on every clip, against 47 to 52 in all three baseline launches. Not
  explained. It's 15 to 21 ms, once per transcription.
- **Memory:** 19 MB after load and 23 MB while transcribing, against 122 and 129; peak 31 MB, against 152; 292 MB left before
  the limit, against 185. The baseline's 1,750 × 1,750 masks (about 93 MiB, by size, stage 8) are most of the 106 MB,
  though no trace shows it.
- **Model load:** 17.0 s (encoder 8.6, decoder 8.4) against 22.5 (14.8 and 7.8).
- **First transcription after load:** 248 ms against 152 later; the baseline's was 1,342 against 805.
- **The 35 s clip parts from HF on the watch but not on the Mac**, where the same packages and Swift give HF's exact 166
  tokens: the last-token near-tie, 0.010 apart.

### V1's own decoder

Built, tested and measured on the watch (below). V1's `Decoder` is a copy of the baseline's, a stand-in. Its own decoder
(`StatefulDecoder` in `versions/v1/pytorch.py`) takes one token per step at fixed shapes, for recordings up to 15 s (750
encoder frames, 96 steps), and keeps the self-attention cache in Core ML state, rows padded from 40 to 64.

| Where                | What                                                                                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Swift, once per clip | audio positions, the mask for padding, the start token; with the cross-attention cache on, its keys and values (Accelerate, the clip's own frames only) |
| Swift, every step    | the token's rotary cos and sin, the mask of filled cache rows, picking the highest score                                                                |
| Core ML, every step  | the token's embedding, the 6 layers, the scores; with the cross-attention cache off, its keys and values too                                            |

The cross-attention cache is one flag (`uses_cross_attention_cache`), and each setting is its own package and its own button
in the app. On a Mac, Core ML plans all but the 5 operations of the token lookup for the Neural Engine, the state's reads
and writes included.

- **Accuracy:** in PyTorch, on and off give the same scores bit for bit, within 1e-3 of `generate()` at every step, with
  its cache. In Core ML, float32 is within 4.6e-5 of PyTorch, and float16 at cosine 0.99999 or better on every step,
  with the same token. All 466 tests pass (`tests/coreml/v1/test_stateful_decoder.py`), `generate()`'s exact tokens
  included, on the 56 test signals that fit in 15 s and a clip of exactly 15.0 s. float32 is checked on a package that
  is given its cache: Core ML state holds only float16, and an earlier project found that on the CPU the rows it writes
  are wrong.
- **test-clean, the 2,382 clips up to 15 s** (238 are longer; these numbers can't be compared with the 4.36% above): HF 4.31%
  (1,772 errors), cache off 4.32% (1,773), cache on 4.29% (1,764). The same text as HF on 2,355 and 2,356. On and off differ
  on 7 clips, and 6 of the 9 errors between them are one clip's (4446-2271-0004). Within chance. Logs:
  `results/v1/coreml_v1_stateful.log`, `results/v1/coreml_v1_stateful_cross_cache.log`.
- **On the Mac** (the app's Swift, two rounds, medians of 10 runs), which has not predicted the watch before: a step takes 1.6
  ms with the cache off and 2.0 to 2.7 with it on, against 5 to 8 and growing for the stand-in. So here the cache costs more
  than it saves. Making it takes 0.8 ms for 1.3 s and 3 to 4 for 15 s. Release to text for 15.0 s: 148 to 151 ms off, 177 to
  200 on, 538 to 554 for the stand-in.

### V1's own decoder on the watch

The same watch and watchOS, Release build, logs received 2026-11-27: each version's app on its first launch after
install, medians of 5 timed runs, in ms. Every run was valid, thermal state stayed nominal, and every run of every clip
gave HF's exact tokens. Both skip the 35 s clip. Cached V1 (above) has the stand-in decoder; the baseline's are from
stage 6. Logs: `results/v1/watch_stateful.log` (cache off), `results/v1/watch_stateful_cross_cache.log` (cache on).

| Clip            | Release to text: baseline | Cached V1 | Cache off | Cache on | Decoder per step: cached V1 | Cache off | Cache on | Cross-attention cache, made once |
| --------------- | ------------------------- | --------- | --------- | -------- | --------------------------- | --------- | -------- | -------------------------------- |
| 1.3 s (4 steps) | 805                       | 152       | 72        | 80       | 31.9                        | 12.3      | 12.7     | 6.2                              |
| 3.7 s (12)      | 1,072                     | 460       | 175       | 199      | 35.9                        | 12.3      | 13.1     | 14.3                             |
| 5.8 s (19)      | 1,326                     | 733       | 279       | 313      | 36.7                        | 12.3      | 13.3     | 14.9                             |
| 9.6 s (25)      | 1,554                     | 945       | 354       | 412      | 36.2                        | 12.3      | 13.3     | 24.7                             |
| 15.0 s (68)     | —                         | —         | 919       | 1,048    | —                           | 12.2      | 13.3     | 38.5                             |

- **Decided: the cross-attention cache stays off.** On, every step is 0.4 to 1.1 ms slower and making the cache costs 6
  to 39 ms per clip: 9 ms more release to text for 1.3 s, 129 ms more for 15 s. The Mac showed the same direction, by
  more (25% to 70% slower steps against 3% to 9% here). Not measured why. A guess: on, each step is handed the keys and
  values, 2 × [6, 8, 750, 64] float16, about 9 MB; off, it gets 750 frames (0.5 MB) and the Neural Engine computes them
  again.
- **The decoder is 3 times faster per step than the stand-in and doesn't grow:** 12.3 ms from the first step to the
  68th, against 32 to 37 for the stand-in. Steps 1 and 2 of the longer clips take about 14. Release to text is 2.1 to
  2.7 times faster than cached V1, and 4.4 to 11 times faster than the baseline.
- **The decoder is still most of the time:** 69% of release to text for 1.3 s, 90% for 15 s. What the 12.3 ms is made of
  wasn't traced. Stage 9's step was 48 ms, of which 12 on the Neural Engine and most of the rest handing the caches
  over; keeping the self-attention cache in state seems to have removed that part, though stage 9's decoder read 1,750
  frames and this one 750.
- **The embedder now takes time with the clip:** 1.8 ms for 1.3 s and 9.2 for 15 s (cache off), against 7 to 9 for every
  clip in cached V1's run. This is the first watch measurement of the change (above).
- **Memory, cache off:** 20 MB after load, 24 while transcribing, peak 29, about cached V1's (19, 23, 27). Cache on: 34,
  38, 42.
- **Model load:** 15.0 s off (encoder 8.5, decoder 6.6), 15.7 s on. Cached V1's 17.0 s was a second launch, so the two
  aren't compared.
- **First transcription after load:** 132 ms off and 127 on, against 72 and 80 later.

## Setup and commands

Needs macOS and Python 3.11.

```sh
./setup.sh                                         # virtualenv, pinned packages, this package, model weights
.venv/bin/python scripts/download_librispeech.py   # LibriSpeech test-clean into data/ (about 350 MB)
.venv/bin/python -m pytest tests/pytorch           # every version's PyTorch modules against HF, about 4 min
.venv/bin/python scripts/convert.py --version baseline   # writes packages/baseline/, about 1 min
.venv/bin/python scripts/convert.py --version v1   # V1's embedder, encoders and stand-in decoder, into packages/v1/, about 1 min
.venv/bin/python scripts/convert.py --version v1_stateful   # V1's own decoder, cross-attention cache off and on, into packages/v1/, about 25 s
.venv/bin/python scripts/export_decoder_tables.py  # the tables its Swift needs, into packages/v1/v1_decoder_tables/
.venv/bin/python scripts/export_watch_benchmark_clips.py   # the watch benchmark's clips into data/watch_benchmark/
.venv/bin/python -m pytest tests/coreml -s         # every version's packages against its PyTorch modules, and joined against HF; -s prints the numbers
.venv/bin/python -m pytest tests/swift -s          # the watch app's Swift, on this Mac; needs the packages, tables and clips above
.venv/bin/python scripts/evaluate.py --version baseline | tee results/baseline/coreml_baseline.log   # the full test-clean run
.venv/bin/python scripts/evaluate.py --version v1 | tee results/v1/coreml_v1.log
.venv/bin/python scripts/evaluate.py --version v1_encoder4 | tee results/v1/coreml_v1_encoder4.log   # with encoder4
.venv/bin/python scripts/evaluate.py --version v1_stateful | tee results/v1/coreml_v1_stateful.log   # V1's own decoder, the 2,382 clips up to 15 s
.venv/bin/python scripts/evaluate.py --version v1_stateful_cross_cache | tee results/v1/coreml_v1_stateful_cross_cache.log   # with the cross-attention cache
```

The watch benchmark is `swift/MoonshineBenchmark.xcodeproj`: watch only, and it depends on nothing outside this repo.
Each model version has its own scheme, which builds its own app with only that version's packages:

| Scheme                          | On the watch      | Model                                  |
| ------------------------------- | ----------------- | -------------------------------------- |
| `BaselineBenchmark`             | Baseline Bench    | the baseline                           |
| `V1CachedBenchmark`             | V1 Cached Bench   | cached V1                              |
| `V1StatefulBenchmark`           | V1 Stateful Bench | stateful V1, cross-attention cache off |
| `V1StatefulCrossCacheBenchmark` | V1 Cross Bench    | stateful V1, cross-attention cache on  |

The code is the same in all four; an app works out its version from the packages in it. For cached V1,
`EmbedderAccelerate` and `AudioFrameReformatter` run on the CPU, then `v1_encoder4_cached` once per chunk of 256 encoder
frames, then `v1_decoder`, which has no cache. Stateful V1 has the same encoder and V1's own decoder (above), and skips
clips over 15 s. All of it runs after release, as for the baseline. The apps bundle the float16 packages from
`packages/baseline/` and `packages/v1/`, the decoder's tables and the clips from `data/watch_benchmark/`, straight from
this repo, so after a new conversion or export, rebuild. The four install side by side, and "launch N since install" in
the log counts each app's own.

- **Benchmark:** run the version's scheme, which is Release; the log's first line says which build ran. Load the model,
  then "Run all clips". Every measurement is a `benchmark |` line in the Xcode console.
- **Profile:** Product > Profile. Every part (embedder, each encoder chunk, each decoder step, ...) is a named
  interval in the Points of Interest track. Whether watchOS records them hasn't been checked yet.
- **Compute plan:** "Compute plan", in a launch of its own, logs which processor Core ML plans each operation for. It
  only describes a decoder's first step, the one-token shape: in stage 8's traces the later steps ran on the CPU.
- Without taps, with a launch argument: `-runAtLaunch` or `-logComputePlanAtLaunch`.

The pipelines of stages 7 to 9 stay in the `WristWhisperBenchmark` target of the wrist-whisper repo, which made every
watch measurement in stages 6 to 9. It bundles `models/cross_attention_cache/`, `models/self_attention_cache/`,
`models/padded_cross_attention/` and `models/baseline/` from this repo as of the `stages-final` tag, so running it again
means checking out that tag and converting there.

## Layout

A version imports shared code, never another version: what V1 took from the baseline is copied into it, so a version
can change without touching the others.

```
src/moonshine_coreml/          the Python package
  reference/                   what every version is checked against
    hugging_face_model.py      the pinned HF model, its generate() reference, token ids
    encoder_window.py          encoder attention window settings, including the reference window B
  data/librispeech.py          downloading and loading LibriSpeech test-clean
  evaluation/
    evaluation.py              word error rate (WER) for any transcribe function; comparing two runs' transcripts
    text_normalization.py      Whisper's normalizer, applied before counting word errors
    comparison.py              cosine similarity per encoder frame or per decoder step
  coreml_tools/                no model code
    conversion.py              tracing and converting any module, the coremltools op fixes, where packages are saved
    prediction.py              loading a package: float32 on the CPU, float16 on CPU + Neural Engine
  decoding.py                  generate()'s greedy loop, for any function that scores the next token
  versions/
    registry.py                every name scripts/convert.py and evaluate.py take: packages, transcriber, longest clip
    baseline/
      pytorch.py               BaselineEncoder: 35 s of audio + frame mask in, encoder frames out
                               BaselineDecoder: tokens so far + encoder frames in, next-token scores out
      coreml.py                their packages: converting, loading, running; BaselineTranscriber joins them
    v1/
      pytorch.py               Pipelines, audio in and token ids out: Base, OverlappingChunks, CachedChunks,
                               CachedSelfAttention, CachedCrossAttention. Components, each converted to its own package:
                               Embedder: audio in, normalized 5 ms frames out
                               Encoder: those frames + frame mask in, encoder frames out
                               OverlappingChunkEncoder: its 4D version, on chunks of 256 encoder frames that overlap
                               CachedChunkEncoder: the same with a cache in place of the overlap
                               Decoder: a copy of BaselineDecoder, a stand-in
                               StatefulDecoder: V1's own, one token per step, the self-attention cache in state, and a
                               flag for the cross-attention cache
                               ExplicitCacheDecoder: the same given its cache, for the float32 tests
      pytorch_support.py       what the components are made of, and what the caller makes once per clip and per step
      coreml.py                their packages: converting, loading, running; TranscriberV1, TranscriberV1Encoder4 and
                               TranscriberV1Stateful join them
swift/MoonshineBenchmark.xcodeproj
                               the watch benchmark, a target and scheme per model version; its two folders are in every
                               target and synchronized, so new files need no project edits
swift/MoonshineBenchmark/      the app: the screen, running the clips, the log lines, the compute plan
swift/Transcription/           transcribing with each model version, also compiled for the Mac by tests/swift
  Shared/
    ModelVersion.swift         the model versions, their packages, and which one an app has
    Transcriber.swift          one version's packages joined: audio in, token ids and timings out
    AudioToEncoderFrames.swift what each version's encoder side does, and the model's numbers
    GreedyDecoder.swift        the baseline's and cached V1's decoder, in generate()'s greedy loop
    SurfaceBackedArray.swift   float16 arrays in IOSurfaces
    TranscriptionTiming.swift  timing each part, and marking it for Instruments
    BenchmarkFailure.swift     the app's errors
  Baseline/BaselineEncoder.swift
                               the baseline's audio to encoder frames
  V1/
    EmbedderAccelerate.swift   V1's embedder with Accelerate, on the CPU
    AudioFrameReformatter.swift
                               its frames as [1, 80, 1, 7000] float16, for a 4D encoder; Encoder takes them as they are
    V1CachedEncoder.swift      V1's audio to encoder frames, CachedChunkEncoder's package once per chunk
    DecoderPreparation.swift   V1's own decoder, once per clip: frames with positions, the mask, the start token
    CrossAttentionCache.swift  V1's own decoder, once per clip: each layer's keys and values, with Accelerate on the CPU
    StatefulDecoder.swift      V1's own decoder in generate()'s greedy loop, with Core ML state
    V1DecoderShape.swift       its sizes, and loading its tables
tests/                         split by layer at the top: PyTorch and Core ML crash in one process, so each runs alone
  pytorch/{baseline,v1}/       each version's PyTorch modules against HF
  coreml/{baseline,v1}/        each version's packages against its PyTorch modules, and joined against HF
  swift/                       the Accelerate embedder against V1's float32 Core ML embedder, its reference
                               the reformatter against numpy, bit for bit
                               V1's encoder frames against Python's with the same package, bit for bit
                               the decoder's preparation against the frames HF's cross-attention receives, bit for bit
                               the cross-attention cache against PyTorch's
                               every version's token ids against HF's on the benchmark clips it takes
scripts/                       one per action, run from the top of the repo with .venv/bin/python: convert.py and
                               evaluate.py (--version), export_decoder_tables.py, export_watch_benchmark_clips.py,
                               export_instruments_trace.py, download_librispeech.py, download_model.py
research/                      one-off studies: the encoder window sweep and comparison that chose window B
packages/baseline/             converted packages (not committed): {encoder,decoder}_{float16,float32}.mlpackage
packages/v1/                   V1's packages (not committed): v1_{embedder_coreml,encoder3,encoder4,encoder4_cached,
                               decoder}_{float16,float32}.mlpackage; its own decoder's:
                               v1_stateful_decoder{,_cross_cache}_float16 and
                               v1_explicit_cache_decoder{,_cross_cache}_float32; and v1_decoder_tables/
results/baseline/, results/v1/ each version's full test-clean runs (coreml_<name>.log) and watch runs (watch*.log)
results/history/               the stages' logs
results/window_comparison/, results/window_sweep/
                               the encoder window study; window_comparison holds the HF transcripts evaluate.py compares
data/                          downloaded test audio and the watch benchmark's exported clips (not committed)
```

## Settled decisions

- **Reference: HF with encoder window B** (16 frames before, 4 after): 4.34% WER on test-clean, against 4.49%
  published (`research/compare_window_variants.py`, `research/sweep_encoder_windows.py`, `results/`).
  Use the sdpa backend and always pass an attention mask, or HF ignores the window entirely.
- **The encoder takes a fixed 35 s input**, zero-padded: the longest test-clean clip is 34.96 s, and Core ML
  is simplest with fixed shapes.
- **The caller computes the encoder frame mask** (`prepare_encoder_inputs`) and passes it to both models.
  Inside the model, coremltools turned that integer arithmetic into float, and float16 miscounted long clips.
  The embedder runs without a mask, which changes no real frame: its convolutions are causal.
- **Masks are built with plain tensor operations**, not HF's mask builders, which use `torch.vmap` and other
  code that tracing or coremltools can't handle. The tests check each mask is identical to HF's.
- **coremltools op fixes** (`coreml_tools/conversion.py`): `asinh` (9.0 emits a Core ML op that doesn't exist; a power
  series below 0.5, since the log formula loses small inputs in float16),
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
- **Known float16 failures** (21 of the Core ML tests' 1,938, 2026-11-27; `tests/swift`'s 257 all pass):
  - The baseline (`tests/coreml/baseline/`), 5 of 490:
    - 4 clips miss the encoder's per-frame bar: 3570-5695-0007 (0.99397, 1.68 s in, the worst), 8555-292519-0003
      (0.99621), 2094-142345-0039 (0.99892) and 8230-279154-0038 (0.99900).
    - Joined, 1 clip, 2830-3980-0003: the same near-tie as V1's (below), "bon" against "beneath".
      These are from its packages as converted on 2026-11-27, with the power series for `asinh` that V1 has. Until then
      its packages were from 2026-11-19, before that formula, and failed differently: 5 encoder clips (the worst at 0.995,
      the same frame of 3570-5695-0007), and joined, the 35 s clip 4507-16021-0047 at its last token, where HF ends the
      transcript and Core ML picked another word, 0.010 apart (the watch app's Swift too, then the 1 failure of
      `tests/swift`). What was measured on those 5 frames still describes these: each is a single frame, at the moment
      speech stops; the error is tiny after the embedder and builds through layers 3-5; PyTorch's own float16 is worst on
      the same frame in 4 of the 5 clips, so these are spots where float16 itself is fragile; Core ML's float16 error is
      about 1.6-1.9 times PyTorch's, at these frames and at typical ones alike.
  - The baseline's full float16 run, with the 2026-11-19 packages (`results/baseline/coreml_baseline.log`), matches HF's
    text on 2562 of 2620 clips. Of the 58 that differ, 23 differ only in punctuation or capitals. Of the 35 whose words
    differ, Core ML is better on 12, worse on 15 and even on 8: 9 more word errors in 53,027. The worst is
    4446-2271-0004, where "Do you know" becomes "Dino" twice (2 errors become 8).
  - Retired with the stages (as of the `stages-final` tag, 2026-11-19 packages): the stage 7 pipeline (cross-attention
    cache) at float16 gives `generate()`'s exact tokens on all 61 test signals, the 35 s clip included: its last-token
    near-tie happens to fall HF's way. On all of test-clean (`results/history/coreml_cross_attention_cache.log`) it
    matches HF's text on 2572 of 2620 clips, and differs from the baseline pipeline's text on 34: 13 only in punctuation
    or capitals; of the 21 whose words differ, the cache is better on 5, worse on 10 and even on 6, 6 more word errors
    in 53,027. That split is within chance (about 30%): both are float16, and near-ties fall differently through a
    different graph.
  - Retired too: the stage 9 one-token step misses the 35 s clip's last-token near-tie in its own test (step 164: Core
    ML picks 27688, PyTorch ends the transcript, 0.010 apart); the clip's worst step cosine is 0.999998. The baseline's
    and stage 7's decoders pass the same test at that step. The stage 9 pipeline gives `generate()`'s exact 166 tokens
    there; its encoder frames and both caches are float16 where the step test's are float32, and which of them tips the
    tie wasn't checked. On all of test-clean (`results/history/coreml_self_attention_cache.log`) it matches HF's text on
    2592 of 2620 clips. Against stage 7 it differs on 38: fewer word errors on 8, more on 5, 5 fewer in all; against the
    baseline on 42: fewer on 7, more on 9, 1 more in all. Within chance, as for stage 7.
  - V1 (`tests/coreml/v1/test_correctness.py`): 6 of 490 tests fail, all float16:
    - Encoder alone, given float32-exact frames, 5 clips: 3 of the baseline's 5 (3570-5695-0007, 7021-79740-0011,
      8555-292519-0003), and 2 others (2830-3980-0003 at 0.9973, 2300-131720-0028 at 0.99896). Which clips miss the bar
      shifts with small changes of the input, and why these do wasn't traced.
    - Joined, 1 clip, 2830-3980-0003: HF picks "bon", V1 "beneath", which HF scored 0.025 apart (LibriSpeech's words are
      "beneath us"). The baseline's near-tie on the 35 s clip falls HF's way here.
      Until 2026-11-27 V1 wasn't the baseline bit for bit at float16: its packages used the power series for `asinh`
      (below 0.5), and the baseline's, stage 7's and stage 9's were converted before it. With the old formula V1's
      embedder and encoder gave the baseline encoder package's frames bit for bit on all 61 signals, so any difference is
      the formula's. With it, 18 of 88,936 non-silent embedder frames missed 0.999 (on 6 clips; the worst of each is
      near-silence); now none does, the worst at 0.99987. Joined, embedder and encoder miss 0.999 on 4 clips instead of 5,
      not a gain to count on: the worst clip went from 0.99502 to 0.99397. On all of test-clean
      (`results/v1/coreml_v1.log`): WER 4.36% (2,311 errors; baseline 4.36%, 2,310; HF 4.34%, 2,301). It matches HF's text
      on 2,566 of 2,620 clips. Against the baseline it differs on 41: 16 only in punctuation or capitals; of the 25 whose
      words differ, fewer word errors on 8, more on 9, even on 8, 1 more in all. Within chance.
  - V1's chunked encoders (`tests/coreml/v1/test_chunk_encoders.py`): 10 of 492 tests fail, all float16, the same 5
    clips on each of the two: 3570-5695-0007 (0.9954, the worst), 2830-3980-0003, 8555-292519-0003, 2300-131720-0028 and
    4507-16021-0047. 9 frames of the 61 signals miss 0.999 against 8 for encoder3 (also 5 clips, 4 of them these), with
    the same mean (1 - cosine 3.5e-5), so it isn't the 4D layout or the chunks. The tokens are `generate()`'s on all 61
    signals for both, at both precisions, from the PyTorch embedder's frames. PyTorch's own float16 (Encoder) misses on
    2 frames of 1 clip, but its CPU kernels may compute in float32 inside an operation, so that doesn't show where the
    error comes from. It wasn't traced. On all of test-clean, V1 with encoder4 in place of encoder3
    (`results/v1/coreml_v1_encoder4.log`, same embedder and decoder packages): WER 4.36% (2,310 errors; V1 4.36%, 2,311;
    HF 4.34%, 2,301). It matches HF's text on 2,571 of 2,620 clips (V1 2,566). Against V1 the text differs on 48: fewer
    word errors on 10, more on 12, the same on 26. Within chance.
  - Retired too: the padded decoder (stage 9 with padded cross-attention rows) misses the same last-token near-tie in
    its own step test as the unpadded one, with the same worst step cosine.
  - A later option: keep some operations in float32, which moves them to the CPU, since the Neural Engine computes
    only in float16. It's weighed against the cost of handing data between the two, measured on the watch.

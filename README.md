# moonshine-coreml

Speech-to-text running fully on an Apple Watch Series 9's Neural Engine. Moonshine AI's tiny speech recognition model
([Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny)) was converted to Core ML,
measured on the watch, then rebuilt around what Instruments showed. The rebuilt version, **V1**, turns a recording into
text **4.4 to 11 times faster** than a naive conversion (the **baseline**), in **a fifth of the memory**, with the
same accuracy.

![Release to text by clip length on Apple Watch Series 9: the baseline takes 805 to 1,554 ms for clips of 1.3 to 9.6 s; V1 takes 72 to 354 ms, and 919 ms for 15 s](results/release_to_text_by_clip_length.png)

|                                        | Baseline                   | V1                         |
| -------------------------------------- | -------------------------- | -------------------------- |
| Release to text, 1.3 s / 9.6 s clip    | 805 / 1,554 ms             | 72 / 354 ms                |
| Memory while transcribing (peak)       | 129 MB (150)               | 24 MB (29)                 |
| Model load                             | 22 s                       | 15 s                       |
| Accuracy (WER)                         | 4.36% (Hugging Face 4.34%) | 4.32% (Hugging Face 4.31%) |
| Longest recording                      | 35 s                       | 15 s                       |

Release to text is the time from the end of the recording to the final tokens, the median of 5 runs on the watch.
WER is on LibriSpeech test-clean: all 2,620 clips for the baseline, the 2,382 up to 15 s for V1, each next to Hugging
Face's own model on the same clips.

## What I found

- **Only the decoder's first step ran on the Neural Engine.** In Instruments' Core ML template, every later step of
  the baseline ran on the CPU, so steps grew with the transcript: 23 ms at step 1, 121 ms by step 160. The decoder was
  converted with a flexible token count, and only its default one-token shape seems to get a Neural Engine program.
- **A cache made the decoder slower to feed.** Caching cross-attention keys and values removed about 20 ms of math per
  step, but handing the 13.4 MB cache to the decoder on every call took much of it back. Core ML copied and
  reformatted it for the Neural Engine each time, created and freed about 4,100 IOSurfaces (17.7 GB) over one run, and
  used 56 MB more memory.
- **Most of the baseline's memory was attention masks.** Its encoder always processes 35 s, and six 1,750 × 1,750
  float32 masks are about 93 MB of its 129 MB, identified by size.
- **The Mac didn't predict the watch.** Padding the cache's rows to the Neural Engine's 64-wide layout made steps
  about 14% faster on the Mac and changed nothing on the watch. Every decision here was made from watch measurements.

## What V1 changed

- **Encoder in chunks.** 256 encoder frames at a time with a cache, instead of a fixed 35 s window: audio to encoder
  frames went from 660 ms to 23 to 33 ms for clips up to 9.6 s, and the 35 s masks went with it.
- **A decoder with fixed shapes and state.** One token per call with every shape fixed, so every step gets a Neural
  Engine program, and the self-attention cache kept in Core ML state (rows padded from 40 to 64) instead of passed in
  and out. 12.3 ms per token, flat from the first to the 68th, against 32 to 37 ms and growing before.
- **No cross-attention cache.** With the stateful decoder, recomputing cross-attention keys and values on the Neural
  Engine every step was faster than handing it a 9 MB cache: the cache cost 0.4 to 1.1 ms per step plus 6 to 39 ms to
  build. Both were measured; the faster one stayed.
- **The embedder on the CPU with Accelerate**, normalizing only the clip's own frames.
- **Fixes for coremltools' float16 ops:** `asinh` (a power series below 0.5), SiLU as `(x/2)·(1 + tanh(x/2))`, and
  `|` on bools.

## How it was measured

The watch benchmark in `swift/` builds one app per model version. Every measurement is a Release build: 1 warm-up and
5 timed runs per clip, medians reported, with thermal state, Low Power Mode and the build configuration logged, and a
run where the app left the foreground thrown out. Every run's token ids are checked against Hugging Face
`generate()`'s. Each Core ML package is tested against the PyTorch module it came from, each PyTorch module against
Hugging Face, and the joined pipeline's WER is measured on LibriSpeech test-clean with the same packages. The logs are
in `results/`.

## Limits

- **15 s per recording.** V1's decoder is sized for 750 encoder frames; the baseline takes 35 s. Longer recordings
  need segmenting.
- **Push-to-talk.** Transcription runs after the recording ends, not while the person speaks.
- **Not yet traced:** what V1's 12.3 ms step is made of. Model load takes 15 s (encoder 8.5 s, decoder 6.6 s).
- English and the tiny model only, on one watch (Series 9, watchOS 26.3).

## The full record

[docs/NOTEBOOK.md](docs/NOTEBOOK.md) has every stage and experiment, the ones that didn't help included, with their
numbers and logs. A streaming version of the same model, released as a Swift package, is in
[swift-moonshine-coreml](https://github.com/dantrejo03/swift-moonshine-coreml) and
[moonshine-coreml-conversion](https://github.com/dantrejo03/moonshine-coreml-conversion).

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

The pipelines of stages 7 to 9 stay in the `WristWhisperBenchmark` target of wrist-whisper, an earlier benchmark app that isn't published, which made every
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
docs/NOTEBOOK.md               every stage and experiment, with their numbers and logs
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

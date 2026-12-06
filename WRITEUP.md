# Speech-to-text on an Apple Watch's Neural Engine

Daniel Trejo · December 2026

A straight Core ML conversion of Moonshine Streaming Tiny, a small speech recognizer, took 1.55 s to transcribe a
9.6-second recording on an Apple Watch Series 9. This writeup follows how it became a pipeline that takes 0.35 s, in a
fifth of the memory, and gives the evidence for each step.

It runs on the watch itself because the app it's for, WristWhisper, is watch-only: dictating on the wrist should work
with the phone left at home and no network, and the recording never leaves the watch. The rebuilt pipeline is called
V1 in the code; here it's the optimized pipeline. The [README](README.md) has the summary, and every number links to
the log it comes from in [results/](results/).

|                                            | Baseline (straight conversion)     | Optimized (V1) |
| ------------------------------------------ | ---------------------------------- | -------------- |
| Latency, 1.3 s / 9.6 s recording           | 805 / 1,554 ms                     | 72 / 354 ms    |
| Time per decoder step                      | 23 ms at first, 124 ms by step 168 | 12.3 ms, flat  |
| Memory while transcribing                  | 129 MB                             | 24 MB          |
| Word error rate above Hugging Face's model | 0.02 points                        | 0.01 points    |

Latency runs from the end of the recording to the transcript's tokens, median of 5 runs on the watch. Word error rate
is measured on LibriSpeech test-clean, against Hugging Face's own model on the same clips, run with the attention
window the Moonshine paper describes ([Appendix A](#appendix-a-hugging-faces-encoder-window-doesnt-match-the-paper)).

**What I learned**

- On the Neural Engine, getting data in and out of a model call can cost more than the math. Moving the decoder onto
  the Neural Engine at first made short dictations up to 24% slower: its math took about 12 ms of each 48 ms step, and
  the largest share of the rest went to copying inputs. Keeping the KV cache inside the model brought the step to
  12.3 ms ([sections 4 and 5](#4-fix-2-a-decoder-with-fixed-shapes-one-token-per-call)), and a cross-attention cache,
  which saves math by passing in more data, didn't pay off ([section 7](#7-what-didnt-help)).
- The Mac doesn't predict the watch. Padding the cross-attention rows to 64 made decoder steps 14% faster on a Mac and
  changed nothing on the watch, and a cross-attention cache slowed steps by up to 70% on the Mac but under 10% on the
  watch. Every decision here was measured on the watch.
- Check float16 frame by frame, not by its tokens. Core ML's built-in SiLU put 96% of the encoder's frames below a
  cosine similarity of 0.999 with PyTorch, yet passed a first check that compared only the output tokens
  ([section 8](#8-making-float16-correct)).
- Check the reference too. Hugging Face's implementation gives each encoder frame a narrower attention window than the
  Moonshine paper describes, one frame short on each side. With the paper's window, its own word error rate on
  LibriSpeech test-clean drops from 4.52% to 4.34%
  ([Appendix A](#appendix-a-hugging-faces-encoder-window-doesnt-match-the-paper)).

**Contents**

1. [Background](#1-background): the model, the target, and what the Neural Engine asks of a model
2. [The baseline, and where its time went](#2-the-baseline-and-where-its-time-went)
3. [Fix 1: the encoder runs in chunks, with a cache](#3-fix-1-the-encoder-runs-in-chunks-with-a-cache)
4. [Fix 2: a decoder with fixed shapes, one token per call](#4-fix-2-a-decoder-with-fixed-shapes-one-token-per-call)
5. [Fix 3: the KV cache lives in Core ML state](#5-fix-3-the-kv-cache-lives-in-core-ml-state)
6. [The embedder runs on the CPU](#6-the-embedder-runs-on-the-cpu)
7. [What didn't help](#7-what-didnt-help)
8. [Making float16 correct](#8-making-float16-correct)
9. [How correctness was checked](#9-how-correctness-was-checked)
10. [How speed was measured](#10-how-speed-was-measured)
11. [Results](#11-results)
12. [Limitations and open questions](#12-limitations-and-open-questions)

Appendices: [A. Hugging Face's encoder window doesn't match the paper](#appendix-a-hugging-faces-encoder-window-doesnt-match-the-paper) ·
[B. Reproducing](#appendix-b-reproducing) · [C. Logs and code names](#appendix-c-logs-and-code-names) ·
[D. The float16 asinh](#appendix-d-the-float16-asinh) ·
[E. Smaller limits and open questions](#appendix-e-smaller-limits-and-open-questions)

---

## 1. Background

### The model

[Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) (Useful Sensors, MIT
license, English only) is an encoder-decoder speech recognizer in three parts:

- The **embedder** cuts audio into 5 ms frames, normalizes each frame and projects it.
- The **encoder**, 6 attention layers that each look at a small window of nearby frames, turns those into one encoder
  frame per 20 ms.
- The **decoder** writes the transcript one token at a time. Each step attends to every encoder frame (cross-attention)
  and to the tokens before it (self-attention).

Two decoder caches come up throughout. The **KV cache** holds the self-attention keys and values of the tokens written
so far, so a step only has to compute the newest token's. The **cross-attention cache** holds the keys and values
projected from the encoder frames, which are the same for every step of a recording.

### Before and after

The optimized pipeline, with the parts that run on the CPU in Swift and the parts Core ML runs:

```mermaid
flowchart LR
    recording(["Recording"]) --> embedder
    subgraph cpu ["CPU: Swift and Accelerate"]
        embedder["Embedder"]
        choose["Pick the next token"]
    end
    subgraph coreml ["Core ML: Neural Engine and CPU"]
        encoder["Encoder<br/>one call per 5 s chunk"]
        decoder["Decoder<br/>one call per token,<br/>KV cache in Core ML state"]
    end
    embedder --> encoder --> decoder --> choose
    choose -->|until the end token| decoder
    choose --> transcript(["Transcript"])
```

|                                 | Baseline                                                | Optimized                                                       |
| ------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------- |
| Embedder                        | inside the encoder's Core ML package                    | Swift, with Accelerate, on the CPU ([6](#6-the-embedder-runs-on-the-cpu)) |
| Encoder                         | one call over a zero-padded 35 s input                  | chunks of about 5 s, with a cache ([3](#3-fix-1-the-encoder-runs-in-chunks-with-a-cache)) |
| Decoder                         | every token so far on every step, a varying input shape | one token per call, every shape fixed ([4](#4-fix-2-a-decoder-with-fixed-shapes-one-token-per-call)) |
| KV cache                        | none: each step recomputes every earlier token          | kept in Core ML state ([5](#5-fix-3-the-kv-cache-lives-in-core-ml-state)) |
| Cross-attention keys and values | recomputed on every step                                | recomputed on every step: a cache measured slower ([7](#7-what-didnt-help)) |
| Longest recording               | 35 s                                                    | 15 s (below)                                                    |

### The target

The use case is dictating a short note on the wrist: hold a button, speak, let go, and the text appears. Nothing is
shown while talking, so the latency that matters runs from letting go to having the transcript. Here, **latency** means
exactly that: from the end of the recording, with the audio in memory, to the transcript's final token ids. Turning
token ids into text isn't included.

The scope that follows from it:

- **Push-to-talk, not streaming.** Streaming, showing text while the person talks, is a different product with a
  different metric. The Swift package's `MoonshineStreaming` covers it; this writeup doesn't.
- **Apple Watch Series 9 or later, on watchOS 11 or later.** A Series 9 is the only watch it was measured on, and
  watchOS 11 is the first with Core ML state, which the optimized decoder needs.
- **Recordings up to 15 s.** That's what a quick note runs to, and it's a starting point rather than a measured limit:
  the model itself is trained for recordings of about 40 s.
- **Greedy decoding**, capped at 6.5 tokens per second of audio, Hugging Face `generate()`'s default for this model.

The length needs a cap because a pipeline with fixed shapes is sized for the longest recording it accepts, and every
recording pays for that size. The cap sets both the decoder's cross-attention input and the size of its KV cache. The
baseline shows what a long window costs: its 35 s input held about 93 MiB of attention masks. watchOS stops an app at
about 315 MB, so raising the cap means measuring memory and speed on the watch again. The cap is
`MAX_RECORDING_SECONDS` in [pytorch_support.py](src/moonshine_coreml/versions/v1/pytorch_support.py).

### What the Neural Engine asks of a model

Core ML runs a model on the watch's CPU and on its Neural Engine, Apple's machine learning accelerator, and decides for
itself which operations go where. Three properties of that split shape everything below:

1. The Neural Engine computes only in float16. Operations that are accurate in float32 can break.
2. Shapes matter. The baseline's decoder, converted to accept a varying number of tokens, ran only its first step on the
   Neural Engine.
3. Moving data in and out of a model call costs time, and it can cost more than the math it saves.

## 2. The baseline, and where its time went

The baseline is the model split into an encoder package and a decoder package and converted as it is, with only the
fixes conversion needed, which section 8 covers.

- The embedder and encoder run in one call over a fixed 35 s input, so every recording is zero-padded to 35 s.
- The decoder takes every token so far on every step, with a varying token count, and has no KV cache: each step
  recomputes every earlier token.

On the watch ([baseline.log](results/watch/baseline.log)):

- The encoder takes about 660 ms for every recording, whatever its length, because it always processes 35 s.
- Each decoder step takes longer than the last. From about step 30 on, every step adds about 0.6 ms, so the last steps
  of a 35 s recording take over 120 ms each (charted in section 5). The decoder's total time grows with roughly the
  square of the transcript's length.
- Memory while transcribing is 129 MB, and most of it is the 35 s window's attention masks rather than the weights.

That's two problems. The encoder does 35 s of work for every recording, which dominates short ones: it's 82% of a
1.3 s recording's latency. The decoder's steps slow down as the transcript grows, which dominates long ones: it's 95%
of a 35 s recording's. Sections 3 to 5 fix them in the order they were found.

Code: [versions/baseline/pytorch.py](src/moonshine_coreml/versions/baseline/pytorch.py)

## 3. Fix 1: the encoder runs in chunks, with a cache

I rebuilt the encoder to run on chunks of 256 encoder frames, about 5 s of audio, instead of one call over 35 s. Each
call keeps all but its last 16 frames. Those aren't final yet: 4 of the layers each look 4 frames ahead, so the last
frames haven't seen enough of what follows, and the next call computes them again. Between calls, the encoder carries
a cache: each attention layer's last 16 keys and values, and the convolutions' last inputs.

![The encoder's calls on a recording: each call computes 256 encoder frames and keeps the first 240; the last 16 aren't final yet, and the next call computes them again, starting from a cache of each attention layer's keys and values for the 16 frames before it](results/encoder_chunks.png)

To measure this change on its own, I first ran the chunked encoder with the baseline's decoder:

|                                                 | Baseline     | Chunked encoder, baseline's decoder |
| ----------------------------------------------- | ------------ | ----------------------------------- |
| Audio to encoder frames, recordings up to 9.6 s | about 660 ms | 23 to 34 ms                         |
| Memory while transcribing                       | 129 MB       | 23 MB                               |
| Word error rate, LibriSpeech test-clean         | 4.36%        | 4.36%                               |

Most of the baseline's memory was its 35 s window's attention masks, not the weights. Instruments showed six heap
blocks the size of a 1,750 × 1,750 float32 mask, about 93 MiB together. The compiled baseline encoder also stored two
masks of that size as text inside its program file, `model.mil`, 21 MB each, which made the package 59 MB.

With the encoder fixed, the decoder was most of the latency, up to 99%. That's where the next two fixes went.

Code: `CachedChunkEncoder` in [versions/v1/pytorch.py](src/moonshine_coreml/versions/v1/pytorch.py),
[V1CachedEncoder.swift](swift/Transcription/V1/V1CachedEncoder.swift). Logs: on the watch,
[chunked_encoder.log](results/watch/chunked_encoder.log); accuracy,
[overlapping_chunk_encoder.log](results/accuracy/overlapping_chunk_encoder.log) and
[whole_recording_encoder.log](results/accuracy/whole_recording_encoder.log).

## 4. Fix 2: a decoder with fixed shapes, one token per call

An Instruments trace of the baseline showed why its decoder steps grew: only step 1 ran on the Neural Engine, and every
later step's math ran on the CPU, in BNNS, Apple's CPU neural network library. The likely cause is that the decoder was
converted with a varying token count (`RangeDim(default=1)`), and Core ML only builds a Neural Engine program for the
default shape.

So I converted the decoder again with every shape fixed, taking one token per call. A decoder that sees only the newest
token needs a KV cache, so this one took the KV cache as an input and returned the updated one as an output on every
call, along with a cross-attention cache built once per recording. It ran with the baseline's 35 s encoder.

A trace of 30 transcriptions showed every step now running on the Neural Engine, and the step time no longer grew. But
each step took about 48 ms, and that made the pipeline slower, not faster:

| Recording | Baseline  | Fixed-shape decoder | Change      |
| --------- | --------: | ------------------: | ----------- |
| 1.3 s     | 806 ms    | 892 ms              | 11% slower  |
| 3.7 s     | 1,077 ms  | 1,304 ms            | 21% slower  |
| 5.8 s     | 1,350 ms  | 1,671 ms            | 24% slower  |
| 9.6 s     | 1,552 ms  | 1,910 ms            | 23% slower  |
| 35 s      | 12,983 ms | 8,690 ms            | 33% faster  |

Latency, median of 5 runs. Both were measured in the benchmark app used for these experiments, so the baseline's
numbers differ slightly from section 11's.

The reason is where the two decoders cross. The baseline's steps start cheaper and grow, and on average they only cost
more than a flat 48 ms once a transcript passes about 87 tokens. Of the recordings measured, only the 35 s one is that
long. The cross-attention cache wasn't what slowed it: against the baseline with that cache alone, this decoder is
still up to 30% slower on the short recordings.

So fixed shapes put the decoder's math on the Neural Engine, but each step still cost 48 ms.

Logs: [baseline_for_experiments.log](results/watch/baseline_for_experiments.log),
[fixed_shape_decoder.log](results/watch/fixed_shape_decoder.log),
[baseline_with_cross_attention_cache.log](results/watch/baseline_with_cross_attention_cache.log).

## 5. Fix 3: the KV cache lives in Core ML state

Instruments split the 48 ms step like this:

| Where the time went                                   | ms per step |
| ----------------------------------------------------- | ----------: |
| Neural Engine                                         | 11.75       |
| CPU, converting the inputs' format                    | 19.4        |
| CPU time the trace couldn't attribute (no call stack) | 9.2         |
| Everything else, in small items                       | about 8     |

The math was a quarter of the step. Nearly all of the conversion, 18.0 of the 19.4 ms, was Core ML's element-by-element
`ElementwiseOpCast<Float16, Float16>`: a cast from float16 to float16, which is a copy, value by value, that leaves the
values unchanged. The decoder was handed two large inputs on every call: the KV cache, 1.7 MB in and out, and the
cross-attention cache, 13.4 MB in.

The trace doesn't say which input was being copied, but it was most likely the KV cache. At the speed the same routine
converts the decoder's output scores, about 12 ns a value, 18 ms is far too little time to copy the cross-attention
cache's 6.7 million values. And padding the cross-attention cache's rows to 64 made it 1.6 times bigger without slowing
the steps.

Without state, everything a Core ML model reads arrives as an input and everything it writes leaves as an output, on
every call. Core ML state (MLState, new in watchOS 11) is a buffer that belongs to the model across calls: the app
creates it once per recording, the model reads and updates it in place, and nothing is handed over. So I moved the
decoder's KV cache there.

My first stateful decoder kept the cache's rows 40 numbers wide. It compiled, but every prediction on the Neural Engine
failed. With the rows padded to 64, the Neural Engine's own layout, it works, and I didn't try 40 again.

The result:

- Each step takes 12.3 ms on average, flat after the first few.
- A 9.6 s recording takes 354 ms, and a 15 s one 919 ms. Section 11 has every length.
- Accuracy is unchanged: across the 2,382 test-clean clips up to 15 s, the pipeline makes one more word error than
  Hugging Face's model.

![Time per decoder step on Apple Watch Series 9: the baseline grows from 23 ms at step 1 to 124 ms at step 168 on a 35 s recording; the optimized decoder stays near 12 ms for all 68 steps of a 15 s recording](results/decoder_step_by_position.png)

Two other things changed at the same time: the cross-attention cache went off, and with the 15 s cap the decoder
attends to fewer than half as many encoder frames. The first explains little: with state, turning the cross-attention
cache back on adds about 1 ms a step, 13.3 ms against 12.3 averaged over every timed step. The shorter input hasn't
been measured on its own, but the trace points to the copies as most of the gain.

Code: `StatefulDecoder` in [versions/v1/pytorch.py](src/moonshine_coreml/versions/v1/pytorch.py),
[StatefulDecoder.swift](swift/Transcription/V1/StatefulDecoder.swift). Logs: on the watch,
[optimized.log](results/watch/optimized.log) and
[optimized_with_cross_attention_cache.log](results/watch/optimized_with_cross_attention_cache.log); accuracy,
[accuracy/optimized.log](results/accuracy/optimized.log).

## 6. The embedder runs on the CPU

I moved the embedder (5 ms frames, each normalized, scaled and passed through `asinh`) out of Core ML and into Swift,
with Accelerate, Apple's CPU vector library. It runs over the recording's own frames only.

Accelerate works in float32 and takes any length, and since the embedder is the first stage, nothing has to leave
Core ML and come back. A Core ML embedder would run in float16, at a fixed length, and might send `asinh` to the CPU
anyway. I didn't time the two against each other on the watch.

- It takes under 10 ms even for a 15 s recording: the `embedder` figure in the log's `parts summary` lines.
- Its output is bit-identical to the embedder converted to Core ML at float32.

Code: [EmbedderAccelerate.swift](swift/Transcription/V1/EmbedderAccelerate.swift), checked by
[tests/swift/test_embedder_accelerate.py](tests/swift/test_embedder_accelerate.py). Log:
[optimized.log](results/watch/optimized.log).

## 7. What didn't help

I tried each of these because it looked like a win. Each measured as no change, or worse.

### The cross-attention cache

The cross-attention keys and values are the same for every step of a recording, so computing them once and passing
them in looks like an obvious saving. On the watch it isn't.

- On the baseline, the cache saved math on every step but handed each call 13.4 MB. The effect on latency was small
  either way, from 4% slower to 11.5% faster, and memory grew by 56 MB.
- On the optimized pipeline, every step got slightly slower, building the cache took up to 39 ms per recording, and
  memory grew by 14 MB.
- Accuracy didn't change beyond chance.

So the optimized pipeline recomputes the cross-attention keys and values on every step. Why the cache loses isn't
known.

Logs: [the baseline with the cache](results/watch/baseline_with_cross_attention_cache.log); the optimized pipeline
[with it](results/watch/optimized_with_cross_attention_cache.log) and [without it](results/watch/optimized.log); its
[accuracy with the cache](results/accuracy/optimized_with_cross_attention_cache.log).

### Caches in IOSurface memory

IOSurface buffers can be read by the Neural Engine directly, which should save copies. On the 48 ms fixed-shape
decoder, steps stayed at 48 ms, though memory dropped by about 20 MB.

Log: [fixed_shape_decoder_iosurface.log](results/watch/fixed_shape_decoder_iosurface.log)

### Padding the cross-attention rows to 64

Padding the rows from 40 numbers to 64, the Neural Engine's own layout, made steps 14% faster on the Mac. On the watch
it changed nothing, and building the padded cache took longer.

Log: [fixed_shape_decoder_padded_cross_rows.log](results/watch/fixed_shape_decoder_padded_cross_rows.log)

### Trusting the Mac

The cross-attention cache slowed decoder steps on a Mac too, but by up to 70%, against under 10% on the watch, and the
padded rows above helped only on the Mac. Every decision here was measured on the watch.

## 8. Making float16 correct

The shipped packages are float16, because that's all the Neural Engine computes in. coremltools 9.0, Apple's converter,
either couldn't convert some of the model's operations or converted them into something inaccurate at float16. The
fixes are in [coreml_tools/conversion.py](src/moonshine_coreml/coreml_tools/conversion.py) and the model code.

**SiLU.** On the Neural Engine, Core ML's built-in SiLU returns 0.0017 at x = 0, where the answer is 0. That sounds
harmless, but most of the encoder's SiLU inputs sit near zero, 61% of them within ±0.25, and the error compounds
through the layers. Rewritten as `(x/2)·(1 + tanh(x/2))`, the error vanishes at 0, because tanh(0) is exactly 0 and the
result is multiplied by x/2. Measured on a Mac's Neural Engine (M1 Pro), the encoder's frames against PyTorch:

|                           | Built-in SiLU    | `(x/2)·(1 + tanh(x/2))` |
| ------------------------- | ---------------- | ----------------------- |
| Frames below cosine 0.999 | 21,720 of 22,540 | 9 of 22,540             |
| Worst frame               | 0.42             | 0.995                   |
| Mean of (1 − cosine)      | 2.0e-2           | 3.8e-5                  |

The obvious rewrite, `x·sigmoid(x)`, doesn't survive: coremltools' `fuse_activation_silu` pass folds it back into the
built-in. Two other sigmoid forms and two polynomials were worse. The built-in SiLU had passed a first check that
compared only tokens.

**asinh.** coremltools 9.0 translates `asinh` into a Core ML operation that doesn't exist, and the textbook formula,
`log(y + sqrt(y² + 1))`, returns 0 in float16 for the small values near-silent audio produces. The replacement uses a
short power series below 0.5 and the log formula above, and stays within one float16 step on 98% of inputs on the
Neural Engine ([Appendix D](#appendix-d-the-float16-asinh)). It matters for the baseline, whose embedder is inside its
float16 encoder package; the optimized pipeline computes `asinh` in float32 on the CPU.

**`|` on boolean tensors.** coremltools 9.0 translates `&` but not `|`, so conversion failed. The fix adds the
translation.

**Attention masks.** Hugging Face builds its masks with `torch.vmap`, which tracing can't record. They're rebuilt from
plain tensor operations, and the tests check each one is identical to Hugging Face's.

**The encoder's frame mask.** Computed inside the model, its integer arithmetic was turned into float by coremltools,
and float16 miscounted the frames of long recordings. The caller now computes it.

I considered two more and dropped them. Rewriting GELU as well: its built-in error near zero is small, and keeping
GELU in float32 improved the encoder's mean error by only about 16%, too little to act on. Keeping some layers in
float32: that moves them to the CPU, and moving data between the CPU and the Neural Engine costs more than the
precision gains.

## 9. How correctness was checked

A speed-up only counts if the text is the same. Every link in the chain is tested against the one before it, and
Hugging Face's own model is the only authority, so a bug in this repo's code can't hide in its own reference.

1. Each PyTorch module against Hugging Face directly, in [tests/pytorch/](tests/pytorch/).
2. Each Core ML package against the PyTorch module it came from, on identical inputs, so a difference can only come
   from conversion or precision, in [tests/coreml/](tests/coreml/).
3. The joined Core ML pipeline against the exact tokens of Hugging Face's `generate()`.
4. The Swift pipeline, the watch app's own code, run on a Mac against the same Hugging Face outputs: 257 tests in
   [tests/swift/](tests/swift/).
5. Word error rate on all of LibriSpeech test-clean, next to Hugging Face on the same clips, by
   [scripts/evaluate.py](scripts/evaluate.py), with the logs in [results/accuracy/](results/accuracy/).
6. On the watch, every timed run's tokens compared with Hugging Face's, and each run's line in the log records whether
   they match.

The reference is Hugging Face's model run with the encoder attention window the Moonshine paper describes, rather than
the one transformers uses by default. The two differ, and the paper's is more accurate
([Appendix A](#appendix-a-hugging-faces-encoder-window-doesnt-match-the-paper)).

The chunked encoder was built in three steps, each tested against the one before: a whole-recording encoder against
Hugging Face, overlapping chunks against the whole recording, and cached chunks against the overlapping ones.

Each comparison has to clear these thresholds:

- float32, on the CPU: within 1e-3 of PyTorch. Most results land near 4e-5.
- float16, on the CPU and the Neural Engine: a cosine similarity of 0.999 or better on every encoder frame and every
  decoder step, the same token at every step, and `generate()`'s exact tokens when joined.
- Every package is also converted at float32 and run on the Mac's CPU, as a diagnostic. If float32 matches, the
  conversion is right, and anything float16 gets wrong is precision. float32 never ships.
- The inputs are 61 test signals: LibriSpeech clips spread by length and across speakers, plus silence and faint noise.

The threshold is per frame because a check on tokens alone let the SiLU bug through.

The thresholds weren't loosened to make the known failures pass. Instead,
[tests/coreml/conftest.py](tests/coreml/conftest.py) marks them as expected failures, so a fresh run shows them as
xfailed. They were found on an M1 Pro, and the marks aren't strict, since another chip's Neural Engine may round
differently.

- 19 of the 1,938 Core ML tests are encoder tests where a few frames of one clip miss the threshold, at places where
  float16 itself is fragile: PyTorch's own float16 is worst on the same frame in 4 of 5 clips. For the
  overlapping-chunk encoder, these are the 9 frames that miss it even with SiLU rewritten, one to three per clip.
- 2 are one clip joined, in both pipelines: Hugging Face picks "bon" and Core ML "beneath", two words Hugging Face's
  model scores almost the same.
- On all of test-clean, the optimized pipeline is within chance of Hugging Face's model.

## 10. How speed was measured

Every speed and memory number comes from one benchmark app,
[swift/MoonshineBenchmark.xcodeproj](swift/MoonshineBenchmark.xcodeproj), run as a Release build on one Series 9, with
one scheme per pipeline and no dependencies outside this repo. Instruments explained why something was slow, but never
supplied the numbers.

The recordings are LibriSpeech clips from 1.3 to 15 s, plus 35 s for the pipelines that accept it, exported with
Hugging Face's tokens by [scripts/export_watch_benchmark_clips.py](scripts/export_watch_benchmark_clips.py). Each gets
1 warm-up and 5 timed runs; results are medians, with ranges in the logs. Every part of a run is timed on its own, from
the embedder to each decoder step's inputs, prediction and token choice. Whatever time no part covers is reported
separately, and a negative remainder means the timing itself is wrong. Each log opens with the build, the device, watchOS,
the thermal state, Low Power Mode and the launch number, and a run where the app left the foreground is marked invalid.
Memory is recorded after load, after each recording, as the peak since launch, and as what's left before watchOS stops
the app.

Two rules came from getting it wrong:

- Check which build ran. My first baseline was a Debug build by mistake: Xcode ran Debug although the scheme said
  Release, and picking each token took 12 ms instead of 0.1. Since then, the first line of every log says which build
  ran.
- Keep diagnostics out of timed runs. Anything between two decoder calls changes the next call: a short sleep between
  steps made later steps up to 16 ms slower, probably because the idle CPU lowered its clock.

As for noise, launches differ by up to 8%, and runs within a launch by 2% to 4%.

Logs: [the Debug build](results/watch/baseline_debug_build.log),
[a gap between decoder steps](results/watch/baseline_gap_between_steps.log).

## 11. Results

Apple Watch Series 9 (Watch7,4), watchOS 26.3, Release build. Medians of 5 timed runs after a warm-up, one launch per
pipeline. Latency runs from the end of the recording, with the audio in memory, to the final token ids.

| Recording (tokens) | Baseline  | Chunked encoder only | Optimized | Optimized against the baseline |
| ------------------ | --------: | -------------------: | --------: | -----------------------------: |
| 1.3 s (5)          | 805 ms    | 152 ms               | 72 ms     | 11.2 × faster                  |
| 3.7 s (13)         | 1,072 ms  | 460 ms               | 175 ms    | 6.1 ×                          |
| 5.8 s (20)         | 1,326 ms  | 733 ms               | 279 ms    | 4.8 ×                          |
| 9.6 s (26)         | 1,554 ms  | 945 ms               | 354 ms    | 4.4 ×                          |
| 15.0 s (69)        | —         | —                    | 919 ms    |                                |
| 35.0 s (169)       | 13,053 ms | 12,430 ms            | —         |                                |

"Chunked encoder only" is the chunked encoder with the baseline's decoder, as in section 3. The optimized pipeline
finishes in 4% to 6% of the recording's own length. Its latency now follows the transcript more than the audio,
because at 12.3 ms per token the decoder is most of it.

|                                             | Baseline                                                 | Optimized                                          |
| ------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------- |
| Decoder step                                | 23 ms at step 1, growing to 124 ms by step 168           | 12.3 ms on average, flat after the first few steps |
| Audio to encoder frames                     | about 660 ms for any recording                           | 20 to 38 ms up to 9.6 s, 62 ms for 15 s            |
| Memory after load / transcribing / peak     | 122 / 129 / 152 MB                                       | 20 / 24 / 29 MB                                    |
| Model load, first launch after install      | 22.5 s                                                   | 15.0 s                                             |
| First transcription after load (1.3 s)      | 1,342 ms                                                 | 132 ms                                             |
| Word error rate, LibriSpeech test-clean     | 4.36% on all 2,620 clips (Hugging Face 4.34%)            | 4.32% on the 2,382 up to 15 s (Hugging Face 4.31%) |
| Share of latency in the decoder             | 18% (1.3 s) to 57% (9.6 s), 95% (35 s)                   | 69% (1.3 s) to 90% (15 s)                          |

Logs: [watch/baseline.log](results/watch/baseline.log), [watch/chunked_encoder.log](results/watch/chunked_encoder.log),
[watch/optimized.log](results/watch/optimized.log); [accuracy/baseline.log](results/accuracy/baseline.log),
[accuracy/optimized.log](results/accuracy/optimized.log).

Every timed run of the optimized pipeline on the watch gave Hugging Face's exact tokens. On the 35 s recording, the
baseline and the chunked-encoder-only pipeline part from Hugging Face at the last token, on a near-tie.

Accuracy held at every step along the way. Word error rate on LibriSpeech test-clean, Core ML at float16, next to
Hugging Face's model with the paper's attention window, on the same clips:

| Pipeline                                                     | WER   | Hugging Face | Log |
| ------------------------------------------------------------ | ----: | -----------: | --- |
| Baseline                                                     | 4.36% | 4.34%        | [baseline.log](results/accuracy/baseline.log) |
| Baseline with a cross-attention cache                        | 4.37% | 4.34%        | [baseline_with_cross_attention_cache.log](results/accuracy/baseline_with_cross_attention_cache.log) |
| Fixed-shape decoder, KV cache passed in and out              | 4.36% | 4.34%        | [fixed_shape_decoder.log](results/accuracy/fixed_shape_decoder.log) |
| The same, cross-attention rows padded to 64                  | 4.36% | 4.34%        | [fixed_shape_decoder_padded_cross_rows.log](results/accuracy/fixed_shape_decoder_padded_cross_rows.log) |
| Rewritten encoder on the whole recording, baseline's decoder | 4.36% | 4.34%        | [whole_recording_encoder.log](results/accuracy/whole_recording_encoder.log) |
| Overlapping-chunk encoder, baseline's decoder                | 4.36% | 4.34%        | [overlapping_chunk_encoder.log](results/accuracy/overlapping_chunk_encoder.log) |
| Optimized, up to 15 s                                        | 4.32% | 4.31%        | [optimized.log](results/accuracy/optimized.log) |
| Optimized with the cross-attention cache, up to 15 s         | 4.29% | 4.31%        | [optimized_with_cross_attention_cache.log](results/accuracy/optimized_with_cross_attention_cache.log) |

Each log lists every clip whose transcript differs from Hugging Face's.

## 12. Limitations and open questions

Limits:

- One watch: a Series 9 on watchOS 26.3.
- English only, and accuracy measured on LibriSpeech test-clean alone: read audiobooks, not noisy audio recorded on a
  wrist.
- Recordings up to 15 s, a product choice rather than a measured limit.

Open questions:

1. What the 12.3 ms decoder step is made of: Neural Engine math against Core ML's own overhead. It wasn't traced, and
   it's the biggest open question.
2. How the drop from 48 to 12.3 ms splits between Core ML state and the shorter cross-attention input. Running the
   stateful decoder on the watch with a 35 s cross-attention input would separate them.

Smaller limits and open questions are in [Appendix E](#appendix-e-smaller-limits-and-open-questions).

---

## Appendix A. Hugging Face's encoder window doesn't match the paper

Each of Moonshine's encoder layers attends to a window of nearby frames. The
[Moonshine Streaming paper](https://download.moonshine.ai/docs/moonshine_streaming_paper.pdf) describes the window the
model was trained with as 16 frames before and 4 after, "up to frame t + 4". Hugging Face's implementation, in
transformers 5.22.2, runs one of two other patterns depending on how it's called:

- sdpa or eager attention with an attention mask: frame t sees t − 15 to t + 3, one frame short at each edge. The
  [mask function](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/moonshine_streaming/modeling_moonshine_streaming.py#L357-L358)
  uses a strict `<` on both edges. This is what the model as shipped does.
- sdpa or eager attention without a mask, or flash attention: full attention, where every frame sees every other.

| Encoder window                           | Word error rate, all 2,620 test-clean clips |
| ---------------------------------------- | ------------------------------------------- |
| The paper's: 16 frames before, 4 after   | 4.34%                                       |
| The shipped mask: 15 before, 3 after     | 4.52%                                       |
| Published by Useful Sensors              | 4.49%                                       |

Useful Sensors' 4.49% was measured with flash attention on an earlier transformers, and I didn't reproduce it.

A sweep of 30 windows on 524 clips agrees: only 16 frames before works, accuracy levels off at 4 frames after, and full
and causal attention both fail.

![Word error rate by encoder attention window on 524 LibriSpeech test-clean clips: 16 frames before and 4 after gives 4.68%; full attention and short windows fail](results/encoder_window/sweep.png)

The paper's window is also the more accurate one, so the shipped mask looks like an off-by-one rather than a deliberate
choice. Every test and every word error rate in this repo uses the paper's window, with the sdpa backend and an
attention mask always passed.

For streaming, where each frame of lookahead adds 20 ms of waiting per lookahead layer, one trade is left without
retraining. Looking 2 frames ahead instead of 4 saves about 40 ms per lookahead layer, and costs about 0.8 points of
word error rate in the sweep.

Logs: [the windows on all of test-clean](results/encoder_window/comparison.log),
[the sweep](results/encoder_window/sweep.log). Code:
[research/compare_window_variants.py](research/compare_window_variants.py),
[research/sweep_encoder_windows.py](research/sweep_encoder_windows.py).

## Appendix B. Reproducing

Needs macOS and Python 3.11, and an Apple Watch Series 9 or later for the benchmark.

```sh
./setup.sh                                                   # virtualenv, pinned packages, model weights
.venv/bin/python scripts/download_librispeech.py             # LibriSpeech test-clean into data/, about 350 MB
.venv/bin/python research/compare_window_variants.py         # Hugging Face's transcripts, the reference for WER
.venv/bin/python -m pytest tests/pytorch                     # PyTorch against Hugging Face
.venv/bin/python scripts/convert.py --version baseline       # the baseline's packages into packages/baseline/
.venv/bin/python scripts/convert.py --version v1             # the rewritten encoders into packages/v1/
.venv/bin/python scripts/convert.py --version v1_stateful    # the optimized decoder into packages/v1/
.venv/bin/python scripts/export_decoder_tables.py            # the tables the Swift decoder needs
.venv/bin/python scripts/export_watch_benchmark_clips.py     # the benchmark's recordings into data/watch_benchmark/
.venv/bin/python -m pytest tests/coreml                      # Core ML against PyTorch and Hugging Face
.venv/bin/python -m pytest tests/swift                       # the watch app's Swift, on this Mac
.venv/bin/python scripts/evaluate.py --version v1_stateful | tee results/accuracy/optimized.log
```

`scripts/evaluate.py` takes any version in [versions/registry.py](src/moonshine_coreml/versions/registry.py).
`v1_stateful` is the optimized pipeline and `v1_stateful_cross_cache` the same with the cross-attention cache on.
`v1` and `v1_overlapping_chunks` are the steps toward the chunked encoder, the whole recording and overlapping chunks,
each with the baseline's decoder.

The watch benchmark: open [swift/MoonshineBenchmark.xcodeproj](swift/MoonshineBenchmark.xcodeproj) and pick a scheme.
`V1StatefulBenchmark` is the optimized pipeline, `V1StatefulCrossCacheBenchmark` the same with the cross-attention
cache on, `V1CachedBenchmark` the chunked encoder with the baseline's decoder, and `BaselineBenchmark` the baseline.
Make sure Run uses the Release configuration, run it on the watch, tap "Load", then "Run all clips". The measurements
are the `benchmark |` lines in the Xcode console. The launch argument `-runAtLaunch` does the same without taps.

## Appendix C. Logs and code names

The code calls the optimized pipeline V1, and the names of its versions, Xcode schemes and packages follow from that:

| In this writeup                                          | In the code and the Xcode schemes                                 |
| -------------------------------------------------------- | ----------------------------------------------------------------- |
| the optimized pipeline                                   | `v1_stateful`, `TranscriberV1Stateful`, `V1StatefulBenchmark`     |
| the optimized pipeline with the cross-attention cache on | `v1_stateful_cross_cache`, `V1StatefulCrossCacheBenchmark`        |
| the chunked encoder with the baseline's decoder          | `V1CachedBenchmark`                                               |
| the rewritten encoder on the whole recording             | `v1`, `TranscriberV1WholeRecording`, `Encoder`                    |
| the overlapping-chunk encoder                            | `v1_overlapping_chunks`, `OverlappingChunkEncoder`                |
| the cached chunk encoder                                 | `CachedChunkEncoder`, `V1CachedEncoder`                           |
| the KV cache                                             | the self-attention cache                                          |

The logs' own lines were printed while the work was in progress, so some use earlier names; each log's first lines say
what ran in this writeup's words. In them, "release to text" is latency and "window B" is the paper's encoder window.

The code for the experiments in sections 4 and 7 is at this repo's `stages-final` tag, and their logs' headers point
to it. They were measured in an earlier benchmark app, so compare them with
[baseline_for_experiments.log](results/watch/baseline_for_experiments.log), the baseline in that app.

Watch logs are the Xcode console filtered to `benchmark |`, with a header saying what ran.

**On the watch** ([results/watch/](results/watch/)):

| Log | What ran |
| --- | -------- |
| [baseline.log](results/watch/baseline.log) | the baseline |
| [chunked_encoder.log](results/watch/chunked_encoder.log) | the chunked encoder with the baseline's decoder |
| [optimized.log](results/watch/optimized.log) | the optimized pipeline |
| [optimized_with_cross_attention_cache.log](results/watch/optimized_with_cross_attention_cache.log) | the optimized pipeline with the cross-attention cache on |
| [baseline_for_experiments.log](results/watch/baseline_for_experiments.log) | the baseline in the benchmark app the experiments below were measured with |
| [baseline_debug_build.log](results/watch/baseline_debug_build.log) | the same, in a Debug build by mistake |
| [baseline_gap_between_steps.log](results/watch/baseline_gap_between_steps.log) | the baseline with a gap after every decoder step: none, busy, asleep |
| [baseline_with_cross_attention_cache.log](results/watch/baseline_with_cross_attention_cache.log) | the baseline with a cross-attention cache |
| [fixed_shape_decoder.log](results/watch/fixed_shape_decoder.log) | the fixed-shape decoder, one token per call, with the KV cache passed in and out |
| [fixed_shape_decoder_iosurface.log](results/watch/fixed_shape_decoder_iosurface.log) | the same with both caches in IOSurface memory |
| [fixed_shape_decoder_padded_cross_rows.log](results/watch/fixed_shape_decoder_padded_cross_rows.log) | the same with the cross-attention rows padded to 64, with and without IOSurfaces |

**Accuracy on a Mac** ([results/accuracy/](results/accuracy/)): one log per pipeline, listed in
[section 11](#11-results). Each is the output of `scripts/evaluate.py`, or, for the experiments, of the code at the
`stages-final` tag.

**Research and charts:**

| File | What it is |
| ---- | ---------- |
| [encoder_window/comparison.log](results/encoder_window/comparison.log) | the paper's window and the shipped masked window on all of test-clean |
| [encoder_window/sweep.log](results/encoder_window/sweep.log), [sweep.png](results/encoder_window/sweep.png), [sweep_summary.json](results/encoder_window/sweep_summary.json) | 30 encoder windows on 524 clips |
| [asinh_float16_formulas.log](results/asinh_float16_formulas.log) | three `asinh` formulas on every float16 input |
| [encoder_chunks.png](results/encoder_chunks.png) | the chunked encoder's calls (section 3), drawn from the code's own sizes by [scripts/plot_encoder_chunks.py](scripts/plot_encoder_chunks.py) |
| [decoder_step_by_position.png](results/decoder_step_by_position.png) | time per decoder step, drawn from the watch logs by [scripts/plot_decoder_steps.py](scripts/plot_decoder_steps.py) |
| [latency_by_recording_length.png](results/latency_by_recording_length.png) | the README's chart, drawn by [scripts/plot_latency_by_recording_length.py](scripts/plot_latency_by_recording_length.py) |

## Appendix D. The float16 asinh

The replacement uses the power series `y − y³/6 + 3y⁵/40 − 15y⁷/336` below 0.5 and
`sign(y)·log(|y| + sqrt(y² + 1))` above. Four terms are the fewest whose own error at 0.5, computed in float64, is under
half a float16 step. Run in float16 on every input the embedder can produce, about 36,000 values:

| Formula                                         | Worst error, in float16 steps                                                  |
| ----------------------------------------------- | ------------------------------------------------------------------------------ |
| The replacement                                 | 1 below 0.5, where the series runs; 3 to 4 just above, where the log formula takes over |
| The textbook form and its odd-symmetric variant | 2,048, below 0.001, where they return 0                                        |

The replacement's worst errors come from float16 rounding inside the log formula, not from the series; the
odd-symmetric form has the same errors there. The switch point at 0.5 was chosen without trying others.

Log: [asinh_float16_formulas.log](results/asinh_float16_formulas.log). Code:
[research/asinh_float16_formulas.py](research/asinh_float16_formulas.py).

## Appendix E. Smaller limits and open questions

- The models take about 15 s to load on a fresh install. What that time is made of wasn't traced, nor what a second
  launch of the same install costs; traces of the earlier pipelines suggest compiling for the Neural Engine took most
  of it.
- The baseline wasn't run on the 15 s recording, so the speed-up against it is measured up to 9.6 s.
- Where each operation of the optimized packages runs on the watch isn't known. Only the Mac's compute plan is.
- The encoder's layout follows Apple's recommendations for the Neural Engine
  ([ml-ane-transformers](https://github.com/apple/ml-ane-transformers)): tensors shaped `[1, C, 1, T]`, linear layers
  as 1 × 1 convolutions, and attention one head at a time. Neither the layout nor the chunk size was compared with
  alternatives.
- The cached chunk encoder was never timed against overlapping chunks without a cache. Without the past, each chunk's
  first 99 frames come out wrong: the convolutions spoil 3, and each of the 6 attention layers spoils the 16 after
  those. So overlapping chunks recompute 99 frames per chunk where the cached encoder recomputes 16. Overlapping chunks
  were built and tested only as a step toward the cached encoder.
- Some numbers have no published log: the Instruments figures, because the traces are too large for git; the Mac
  timings in section 7; the SiLU measurements in section 8; and the frame miscount that moved the encoder's frame mask
  to the caller.

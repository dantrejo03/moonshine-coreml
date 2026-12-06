# moonshine-coreml

A 9.6-second dictation becomes text in 0.35 s instead of 1.55 s, entirely on an Apple Watch.

![Latency by recording length on Apple Watch Series 9: the baseline takes 805 to 1,554 ms for recordings of 1.3 to 9.6 s; the optimized pipeline takes 72 to 354 ms, and 919 ms for 15 s](results/latency_by_recording_length.png)

This repo converts Useful Sensors' [Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny)
speech recognizer to Core ML and rebuilds it for an Apple Watch Series 9, measuring every change on the watch. It's
built for push-to-talk dictation in WristWhisper, a watch-only app: transcribing on the wrist works with the phone left
at home and no network, and the recording never leaves the watch. The rebuilt pipeline, called V1 in the code, is 4.4
to 11 times faster than a straight conversion of the model, the baseline.

|                                     | Baseline                    | Optimized (V1)        |
| ----------------------------------- | --------------------------- | --------------------- |
| Latency, 1.3 s / 9.6 s recording    | 805 / 1,554 ms              | 72 / 354 ms           |
| Time per decoder step               | 23 ms at first, then grows  | 12.3 ms, flat         |
| Memory while transcribing / at peak | 129 / 152 MB                | 24 / 29 MB            |
| Word error rate (Hugging Face's)    | 4.36% (4.34%)               | 4.32% (4.31%)         |

Latency runs from the end of the recording to the transcript, median of 5 runs on the watch. Word error rate is
measured on LibriSpeech test-clean. In brackets is Hugging Face's own model on the same clips, with the encoder window
the Moonshine paper describes ([below](#how-it-was-checked)). The baseline was measured on all 2,620 clips and the
optimized pipeline on the 2,382 up to 15 s, so compare each number with its brackets rather than across.
[All the results](WRITEUP.md#11-results)

## What made it fast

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

1. **The encoder runs in chunks, with a cache.** The baseline ran it once over a zero-padded 35 s window, so a 1-second
   recording cost as much as a 35-second one, and most of the memory went to that window's attention masks. In chunks,
   a recording of up to 9.6 s becomes encoder frames in 20 to 38 ms instead of 660.
   [More](WRITEUP.md#3-fix-1-the-encoder-runs-in-chunks-with-a-cache)
2. **Fixed shapes put the decoder on the Neural Engine, and at first made it slower.** The baseline's decoder accepted
   any number of tokens, and Core ML ran every step after the first on the CPU, each slower than the last. With every
   shape fixed, every step ran on the Neural Engine at a flat 48 ms. That only beats the baseline's growing steps on
   long transcripts, so short dictations got up to 24% slower until the next change.
   [More](WRITEUP.md#4-fix-2-a-decoder-with-fixed-shapes-one-token-per-call)
3. **The KV cache lives in Core ML state.** Of each 48 ms step, the Neural Engine's math took 12 ms. Most of the rest
   was likely spent copying the KV cache, the decoder's memory of earlier tokens, in and out of every call. Core ML
   state keeps it inside the model between calls, and a step now takes 12.3 ms.
   [More](WRITEUP.md#5-fix-3-the-kv-cache-lives-in-core-ml-state)

It also took rewriting three operations that coremltools converts badly at float16, the only precision the Neural
Engine computes in. Core ML's built-in SiLU alone pushed 96% of the encoder's frames below the accuracy bar.
[More](WRITEUP.md#8-making-float16-correct)

## How it was checked

Each step of the conversion is tested against the one before it, back to Hugging Face's model, and every timed run of
the optimized pipeline on the watch gave Hugging Face's exact tokens
([correctness](WRITEUP.md#9-how-correctness-was-checked), [speed](WRITEUP.md#10-how-speed-was-measured)). Along the
way, the checks found what looks like an off-by-one in the
[attention mask in transformers](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/moonshine_streaming/modeling_moonshine_streaming.py#L357-L358),
against the [Moonshine paper](https://download.moonshine.ai/docs/moonshine_streaming_paper.pdf): with the paper's
window, Hugging Face's model scores 4.34% instead of 4.52%, so every comparison here uses the paper's window
([details](WRITEUP.md#appendix-a-hugging-faces-encoder-window-doesnt-match-the-paper)). Limits: one watch,
English only, recordings up to 15 s, and accuracy measured on read audiobooks
([all of them](WRITEUP.md#12-limitations-and-open-questions)).

## Links

- [The writeup](WRITEUP.md): the whole story, with the evidence for every number.
- The models on Hugging Face:
  [dantrejo03/moonshine-streaming-tiny-coreml](https://huggingface.co/dantrejo03/moonshine-streaming-tiny-coreml).
- The Swift package that runs them in an app: [swift-moonshine-coreml](https://github.com/dantrejo03/swift-moonshine-coreml).
- The code: the optimized pipeline in [versions/v1/pytorch.py](src/moonshine_coreml/versions/v1/pytorch.py) and
  [swift/Transcription/V1/](swift/Transcription/V1/), the float16 fixes in
  [coreml_tools/conversion.py](src/moonshine_coreml/coreml_tools/conversion.py), the checks in [tests/](tests/), and
  the logs behind every number in [results/](results/).
- [Reproducing](WRITEUP.md#appendix-b-reproducing) everything, from setup to the watch benchmark.

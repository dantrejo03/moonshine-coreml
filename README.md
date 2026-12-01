# moonshine-coreml

Speech-to-text on an Apple Watch's Neural Engine. Useful Sensors'
[Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) converted from PyTorch to
Core ML, measured on an Apple Watch Series 9, and rebuilt around what the measurements showed. The rebuilt pipeline,
**V1**, turns a recording into text **4.4 to 11 times faster** than a naive conversion (the **baseline**), in **a fifth
of the memory**, with the same accuracy.

The converted models are on Hugging Face as [dantrejo03/moonshine-coreml](https://huggingface.co/dantrejo03/moonshine-coreml),
and the Swift package [swift-moonshine-coreml](https://github.com/dantrejo03/swift-moonshine-coreml) runs them in an app.

![Release to text by clip length on Apple Watch Series 9: the baseline takes 805 to 1,554 ms for clips of 1.3 to 9.6 s; V1 takes 72 to 354 ms, and 919 ms for 15 s](results/release_to_text_by_clip_length.png)

|                                     | Baseline                   | V1                         |
| ----------------------------------- | -------------------------- | -------------------------- |
| Release to text, 1.3 s / 9.6 s clip | 805 / 1,554 ms             | 72 / 354 ms                |
| Decoder step                        | 23 to 121 ms, growing      | 12.3 ms, flat              |
| Memory while transcribing (peak)    | 129 MB (150)               | 24 MB (29)                 |
| Accuracy (WER, LibriSpeech)         | 4.36% (Hugging Face 4.34%) | 4.32% (Hugging Face 4.31%) |

Release to text: from the end of the recording to the final tokens, median of 5 runs on the watch. WER on LibriSpeech
test-clean, next to Hugging Face's own model on the same clips: all 2,620 clips for the baseline, the 2,382 up to 15 s
for V1.

## Where to look

| Code | What it is |
| --- | --- |
| [versions/v1/pytorch.py](src/moonshine_coreml/versions/v1/pytorch.py) | the model rebuilt for the Neural Engine: chunked encoder with a cache, one-token decoder with its cache in Core ML state |
| [versions/baseline/pytorch.py](src/moonshine_coreml/versions/baseline/pytorch.py) | the naive conversion V1 is measured against |
| [coreml_tools/conversion.py](src/moonshine_coreml/coreml_tools/conversion.py) | fixes for coremltools' float16 ops: `asinh`, SiLU, `\|` on bools |
| [swift/Transcription/V1/](swift/Transcription/V1/) | the pipeline on the watch: embedder with Accelerate, chunked encoder, decoder loop |
| [swift/MoonshineBenchmark.xcodeproj](swift/MoonshineBenchmark.xcodeproj) | the watch benchmark app, one scheme per model version |
| [tests/](tests/) | every link checked against the one before: PyTorch against Hugging Face, Core ML against PyTorch, the Swift pipeline against Hugging Face's tokens |
| [research/](research/) | the encoder window choice and the `asinh` formula, measured |
| [results/](results/) | the logs behind every number |

## Running it

Needs macOS and Python 3.11.

```sh
./setup.sh                                                   # virtualenv, pinned packages, model weights
.venv/bin/python scripts/download_librispeech.py             # LibriSpeech test-clean into data/, about 350 MB
.venv/bin/python -m pytest tests/pytorch                     # PyTorch against Hugging Face
.venv/bin/python scripts/convert.py --version v1             # V1's encoder into packages/v1/
.venv/bin/python scripts/convert.py --version v1_stateful    # V1's decoder into packages/v1/
.venv/bin/python scripts/export_decoder_tables.py            # the tables the Swift decoder needs
.venv/bin/python scripts/export_watch_benchmark_clips.py     # the benchmark's clips into data/watch_benchmark/
.venv/bin/python -m pytest tests/coreml                      # Core ML against PyTorch and Hugging Face
.venv/bin/python -m pytest tests/swift                       # the watch app's Swift, on this Mac
.venv/bin/python scripts/evaluate.py --version v1_stateful   # WER on test-clean
```

`--version baseline` converts and evaluates the baseline the same way. The watch benchmark is
`swift/MoonshineBenchmark.xcodeproj`: run a version's scheme (Release) on a watch, load the model, then "Run all
clips"; the measurements are the `benchmark |` lines in the Xcode console.

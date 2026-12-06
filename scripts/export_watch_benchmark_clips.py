"""Exports the clips the watch benchmark runs, with HF's token ids for each, so the watch can check its own output.

    .venv/bin/python scripts/export_watch_benchmark_clips.py

The clips are the tests' 5 spread by length, from the shortest (1.3 s) to the longest (35 s) in test-clean, and one of
exactly 15.0 s, the most V1's own decoder takes. Writes
data/watch_benchmark/ (gitignored), which swift/MoonshineBenchmark.xcodeproj bundles:
  clips.json   for each clip: its id, sample count, real encoder frame count, and HF generate()'s token ids and text
  <id>.f32     the clip's samples as raw little-endian float32: exactly what the Python pipeline feeds the encoder
HF's model runs with the paper's encoder window, the reference every test uses. Rerun this after changing the reference.
"""

import json
import shutil

from moonshine_coreml.reference.encoder_window import (
    REFERENCE_ENCODER_WINDOW,
    lookahead_layer_indices,
    set_encoder_window,
)
from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE, generate_token_ids, load_model_and_tokenizer
from moonshine_coreml import REPOSITORY_ROOT
from moonshine_coreml.evaluation.librispeech import (
    load_audio_samples,
    load_librispeech_test_clean_utterances,
    select_utterances_spread_by_length,
)
from moonshine_coreml.versions.baseline.pytorch import count_real_encoder_frames

WATCH_BENCHMARK_DIRECTORY = REPOSITORY_ROOT / "data" / "watch_benchmark"
SPREAD_CLIP_COUNT = 5
CLIP_OF_EXACTLY_15_SECONDS = "7176-88083-0013"


def main() -> None:
    model, tokenizer = load_model_and_tokenizer()
    set_encoder_window(model, REFERENCE_ENCODER_WINDOW, lookahead_layer_indices(model))
    every_utterance = load_librispeech_test_clean_utterances()
    utterances = select_utterances_spread_by_length(every_utterance, SPREAD_CLIP_COUNT)
    (utterance_of_15_seconds,) = [u for u in every_utterance if u.utterance_id == CLIP_OF_EXACTLY_15_SECONDS]
    # Shortest to longest: before the last of the spread, the 35 s one.
    utterances.insert(SPREAD_CLIP_COUNT - 1, utterance_of_15_seconds)

    # Written from scratch each time, so no clip from an earlier export is left behind.
    shutil.rmtree(WATCH_BENCHMARK_DIRECTORY, ignore_errors=True)
    WATCH_BENCHMARK_DIRECTORY.mkdir(parents=True)
    clips = []
    for utterance in utterances:
        audio_samples = load_audio_samples(utterance.audio_path)
        audio_file_name = f"{utterance.utterance_id}.f32"
        audio_samples.astype("<f4").tofile(WATCH_BENCHMARK_DIRECTORY / audio_file_name)
        hugging_face_token_ids = generate_token_ids(model, audio_samples)
        clips.append({
            "utterance_id": utterance.utterance_id,
            "audio_file_name": audio_file_name,
            "sample_count": len(audio_samples),
            "real_encoder_frame_count": count_real_encoder_frames(len(audio_samples)),
            "librispeech_transcript": utterance.reference_transcript,
            "hugging_face_token_ids": hugging_face_token_ids,
            "hugging_face_transcript": tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True),
        })
        print(f"{utterance.utterance_id}: {len(audio_samples) / SAMPLE_RATE:.2f} s, "
              f"{len(hugging_face_token_ids)} tokens", flush=True)

    (WATCH_BENCHMARK_DIRECTORY / "clips.json").write_text(json.dumps({"clips": clips}, indent=2) + "\n")
    print(f"Wrote {len(clips)} clips to {WATCH_BENCHMARK_DIRECTORY}")


if __name__ == "__main__":
    main()

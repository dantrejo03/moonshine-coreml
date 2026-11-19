"""The full run: the Core ML baseline at float16 (CPU + Neural Engine, as it ships) on LibriSpeech test-clean, against
HF's full model.

Run from the top of the repo:
    .venv/bin/python scripts/evaluate_coreml_baseline.py | tee results/coreml_baseline.log   # all 2620 clips
    .venv/bin/python scripts/evaluate_coreml_baseline.py --utterance-limit 50              # quick check

HF's transcripts come from the window B run of scripts/compare_window_variants.py
(results/window_comparison/before=16_after=4.jsonl). Prints both word error rates over the same utterances, then every
utterance whose transcript differs from HF's, with each side's word errors. There is no pass bar: the first run is
for reading the differences. Per-utterance transcripts are written to results/coreml_baseline/float16.jsonl.
"""

import argparse
from pathlib import Path

from moonshine_coreml.coreml.pipeline import CoreMLTranscriber
from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW
from moonshine_coreml.evaluation import evaluate_transcriber, find_differing_transcripts, load_per_utterance_results
from moonshine_coreml.librispeech import load_librispeech_test_clean_utterances

PRECISION_NAME = "float16"
RESULTS_DIRECTORY = Path(__file__).resolve().parent.parent / "results"
HUGGING_FACE_RESULTS_PATH = RESULTS_DIRECTORY / "window_comparison" / f"{REFERENCE_ENCODER_WINDOW.label}.jsonl"
COREML_RESULTS_PATH = RESULTS_DIRECTORY / "coreml_baseline" / f"{PRECISION_NAME}.jsonl"


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--utterance-limit", type=int, help="only use the first N utterances (quick check)")
    arguments = argument_parser.parse_args()
    if not HUGGING_FACE_RESULTS_PATH.exists():
        raise FileNotFoundError(f"{HUGGING_FACE_RESULTS_PATH} is missing; run scripts/compare_window_variants.py first")

    utterances = load_librispeech_test_clean_utterances()[: arguments.utterance_limit]
    transcriber = CoreMLTranscriber.load(PRECISION_NAME)
    print(f"Evaluating Core ML {PRECISION_NAME} on {len(utterances)} utterances", flush=True)
    coreml_result = evaluate_transcriber(
        transcriber.transcribe, utterances, COREML_RESULTS_PATH, progress_label=f"Core ML {PRECISION_NAME}"
    )

    hugging_face_results = load_per_utterance_results(HUGGING_FACE_RESULTS_PATH)
    hugging_face_word_error_count = sum(hugging_face_results[u.utterance_id]["word_errors"] for u in utterances)
    reference_word_count = coreml_result.reference_word_count
    differences = find_differing_transcripts(COREML_RESULTS_PATH, HUGGING_FACE_RESULTS_PATH)
    print(f"\n{len(utterances)} utterances, {reference_word_count} words")
    print(f"  HF generate(), window B  WER {100 * hugging_face_word_error_count / reference_word_count:.2f}%  "
          f"({hugging_face_word_error_count} errors)")
    print(f"  Core ML {PRECISION_NAME:16} WER {coreml_result.word_error_rate_percent:.2f}%  "
          f"({coreml_result.word_error_count} errors, {coreml_result.seconds_taken:.0f} s)")
    print(f"  Transcripts differ on {len(differences)} of {len(utterances)} utterances")
    for difference in differences:
        print(f"\n  {difference.utterance_id}: word errors HF {difference.second_result['word_errors']}, "
              f"Core ML {difference.first_result['word_errors']}")
        print(f"    LibriSpeech: {difference.reference_transcript}")
        print(f"    HF:          {difference.second_result['hypothesis_transcript']}")
        print(f"    Core ML:     {difference.first_result['hypothesis_transcript']}")


if __name__ == "__main__":
    main()

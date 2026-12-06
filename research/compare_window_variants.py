"""Decides which encoder window is the real Moonshine Streaming model: the one HF ships, or the one the paper describes.

  HF as shipped: 15 frames before, 3 after  - what transformers' code does with the shipped config
  paper:         16 frames before, 4 after  - what the paper describes ("up to frame t + 4")

Both run on all of LibriSpeech test-clean with everything else held fixed. The published WER is 4.49%;
the window with the lower WER (and closer to 4.49%) becomes our reference for checking Core ML against.

Run from the top of the repo: .venv/bin/python research/compare_window_variants.py
Takes about 9 minutes per window on an M-series Mac. For a quick check: --utterance-limit 100
Per-utterance transcripts are written to results/encoder_window/comparison/<window>.jsonl; the printout is
results/encoder_window/comparison.log.
"""

import argparse

from moonshine_coreml.reference.encoder_window import REFERENCE_ENCODER_WINDOW, EncoderWindow
from moonshine_coreml.evaluation.evaluation import (
    ENCODER_WINDOW_RESULTS_DIRECTORY,
    evaluate_encoder_window,
    find_differing_transcripts,
)
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.evaluation.librispeech import load_librispeech_test_clean_utterances

PUBLISHED_TEST_CLEAN_WER_PERCENT = 4.49
CANDIDATE_WINDOWS = {
    "HF as shipped": EncoderWindow(frames_before=15, frames_after=3),
    "paper": REFERENCE_ENCODER_WINDOW,
}
TRANSCRIPTS_DIRECTORY = ENCODER_WINDOW_RESULTS_DIRECTORY / "comparison"


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--utterance-limit", type=int, help="only use the first N utterances (quick check)")
    arguments = argument_parser.parse_args()

    utterances = load_librispeech_test_clean_utterances()[: arguments.utterance_limit]
    model, tokenizer = load_model_and_tokenizer()

    results_by_name = {}
    results_paths = []
    for candidate_name, window in CANDIDATE_WINDOWS.items():
        print(f"Evaluating {candidate_name}: {window.label}", flush=True)
        results_path = TRANSCRIPTS_DIRECTORY / f"{window.label}.jsonl"
        results_by_name[candidate_name] = evaluate_encoder_window(model, tokenizer, utterances, window, results_path)
        results_paths.append(results_path)

    print(f"\n{len(utterances)} utterances. Published WER: {PUBLISHED_TEST_CLEAN_WER_PERCENT}%")
    for candidate_name, result in results_by_name.items():
        print(f"  {candidate_name:20} WER {result.word_error_rate_percent:.2f}%  "
              f"({result.word_error_count} errors / {result.reference_word_count} words, {result.seconds_taken:.0f} s)")
    differing = len(find_differing_transcripts(*results_paths))
    print(f"  Transcripts differ on {differing} of {len(utterances)} utterances")


if __name__ == "__main__":
    main()

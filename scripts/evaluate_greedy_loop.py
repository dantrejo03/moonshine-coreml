"""Measures the naive PyTorch pipeline's WER on LibriSpeech test-clean (our greedy loop in place of generate()).

Done when it matches the reference: generate() with window B (4.34% WER on all of test-clean), with
transcripts in results/window_comparison/before=16_after=4.jsonl (made by compare_window_variants.py).
The reference WER is recomputed on the same clips, so a partial run is compared like for like.
tests/pytorch/test_pipeline.py checks the same thing pass/fail on fewer clips; this run measures and logs it.

Run from the top of the repo: .venv/bin/python scripts/evaluate_greedy_loop.py
Uses every 10th clip by default (262 of 2620, a few minutes): the naive decoder recomputes every token
on every step, so all 2620 take about 30 minutes. --utterance-step 1 for all of them.
Per-utterance transcripts are written to results/greedy_loop/transcripts.jsonl.
"""

import argparse
import json
from pathlib import Path

from moonshine_coreml.evaluation import evaluate_transcriber
from moonshine_coreml.librispeech import load_librispeech_test_clean_utterances
from moonshine_coreml.pytorch.pipeline import load_naive_pytorch_pipeline, transcribe_with_greedy_loop

RESULTS_DIRECTORY = Path(__file__).resolve().parent.parent / "results"
REFERENCE_RESULTS_PATH = RESULTS_DIRECTORY / "window_comparison" / "before=16_after=4.jsonl"
GREEDY_LOOP_RESULTS_PATH = RESULTS_DIRECTORY / "greedy_loop" / "transcripts.jsonl"


def load_results_by_utterance_id(results_path: Path) -> dict[str, dict]:
    return {result["utterance_id"]: result for result in map(json.loads, results_path.read_text().splitlines())}


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--utterance-step", type=int, default=10, help="use every Nth utterance (1 = all)")
    arguments = argument_parser.parse_args()

    if not REFERENCE_RESULTS_PATH.is_file():
        raise FileNotFoundError(f"{REFERENCE_RESULTS_PATH} is missing; run scripts/compare_window_variants.py first")
    reference_results = load_results_by_utterance_id(REFERENCE_RESULTS_PATH)

    utterances = load_librispeech_test_clean_utterances()[:: arguments.utterance_step]
    naive_encoder, naive_decoder, tokenizer = load_naive_pytorch_pipeline()
    result = evaluate_transcriber(
        lambda audio_samples: transcribe_with_greedy_loop(naive_encoder, naive_decoder, tokenizer, audio_samples),
        utterances,
        GREEDY_LOOP_RESULTS_PATH,
        progress_label="naive pipeline",
    )

    greedy_loop_results = load_results_by_utterance_id(GREEDY_LOOP_RESULTS_PATH)
    reference_word_errors_on_same_clips = sum(
        reference_results[utterance_id]["word_errors"] for utterance_id in greedy_loop_results
    )
    differing_utterance_ids = [
        utterance_id
        for utterance_id, greedy_loop_result in greedy_loop_results.items()
        if greedy_loop_result["hypothesis_transcript"] != reference_results[utterance_id]["hypothesis_transcript"]
    ]
    print(f"\n{result.utterance_count} utterances (1 in every {arguments.utterance_step} of test-clean)")
    print(f"  Reference (generate(), window B) WER {100 * reference_word_errors_on_same_clips / result.reference_word_count:.2f}%  "
          f"({reference_word_errors_on_same_clips} errors / {result.reference_word_count} words)")
    print(f"  Greedy loop                      WER {result.word_error_rate_percent:.2f}%  "
          f"({result.word_error_count} errors / {result.reference_word_count} words, {result.seconds_taken:.0f} s)")
    print(f"  Transcripts differ from the reference on {len(differing_utterance_ids)} of {result.utterance_count} utterances")
    for utterance_id in differing_utterance_ids:
        print(f"    {utterance_id}\n      reference:   {reference_results[utterance_id]['hypothesis_transcript']}\n"
              f"      greedy loop: {greedy_loop_results[utterance_id]['hypothesis_transcript']}")


if __name__ == "__main__":
    main()

"""The full run: a Core ML pipeline at float16 (CPU + Neural Engine, as it ships) on LibriSpeech test-clean, against
HF's full model.

Run from the top of the repo:
    .venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline baseline | tee results/coreml_baseline.log
    .venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline cross_attention_cache \\
        | tee results/coreml_cross_attention_cache.log
    .venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline self_attention_cache \\
        | tee results/coreml_self_attention_cache.log
    .venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline padded_cross_attention \\
        | tee results/coreml_padded_cross_attention.log
    .venv/bin/python scripts/evaluate_coreml_pipeline.py --pipeline cross_attention_cache --utterance-limit 50  # quick

Pipelines: baseline (stage 5), cross_attention_cache (stage 7), self_attention_cache (stage 9), and
padded_cross_attention (stage 9 with cross-attention cache rows padded from 40 to 64); see
src/moonshine_coreml/coreml/pipeline.py.

HF's transcripts come from the window B run of scripts/compare_window_variants.py
(results/window_comparison/before=16_after=4.jsonl). Prints both word error rates over the same utterances, then every
utterance whose transcript differs from HF's, with each side's word errors. There is no pass bar: the run is for
reading the differences. Per-utterance transcripts are written to results/coreml_<pipeline>/float16.jsonl.
"""

import argparse
from pathlib import Path

from moonshine_coreml.coreml.pipeline import (
    BaselineTranscriber,
    CrossAttentionCacheTranscriber,
    SelfAttentionCacheTranscriber,
)
from moonshine_coreml.encoder_window import REFERENCE_ENCODER_WINDOW
from moonshine_coreml.evaluation import evaluate_transcriber, find_differing_transcripts, load_per_utterance_results
from moonshine_coreml.librispeech import load_librispeech_test_clean_utterances

PRECISION_NAME = "float16"
LOAD_TRANSCRIBER_BY_PIPELINE_NAME = {
    "baseline": BaselineTranscriber.load,
    "cross_attention_cache": CrossAttentionCacheTranscriber.load,
    "self_attention_cache": SelfAttentionCacheTranscriber.load,
    "padded_cross_attention": SelfAttentionCacheTranscriber.load_with_padded_cross_attention_rows,
}
RESULTS_DIRECTORY = Path(__file__).resolve().parent.parent / "results"
HUGGING_FACE_RESULTS_PATH = RESULTS_DIRECTORY / "window_comparison" / f"{REFERENCE_ENCODER_WINDOW.label}.jsonl"


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--pipeline", required=True, choices=list(LOAD_TRANSCRIBER_BY_PIPELINE_NAME))
    argument_parser.add_argument("--utterance-limit", type=int, help="only use the first N utterances (quick check)")
    arguments = argument_parser.parse_args()
    if not HUGGING_FACE_RESULTS_PATH.exists():
        raise FileNotFoundError(f"{HUGGING_FACE_RESULTS_PATH} is missing; run scripts/compare_window_variants.py first")

    utterances = load_librispeech_test_clean_utterances()[: arguments.utterance_limit]
    transcriber = LOAD_TRANSCRIBER_BY_PIPELINE_NAME[arguments.pipeline](PRECISION_NAME)
    coreml_label = f"Core ML {arguments.pipeline} {PRECISION_NAME}"
    coreml_results_path = RESULTS_DIRECTORY / f"coreml_{arguments.pipeline}" / f"{PRECISION_NAME}.jsonl"
    print(f"Evaluating {coreml_label} on {len(utterances)} utterances", flush=True)
    coreml_result = evaluate_transcriber(
        transcriber.transcribe, utterances, coreml_results_path, progress_label=coreml_label
    )

    hugging_face_results = load_per_utterance_results(HUGGING_FACE_RESULTS_PATH)
    hugging_face_word_error_count = sum(hugging_face_results[u.utterance_id]["word_errors"] for u in utterances)
    reference_word_count = coreml_result.reference_word_count
    differences = find_differing_transcripts(coreml_results_path, HUGGING_FACE_RESULTS_PATH)
    hugging_face_label = "HF generate(), window B"
    hugging_face_word_error_rate_percent = 100 * hugging_face_word_error_count / reference_word_count
    label_width = max(len(coreml_label), len(hugging_face_label))
    print(f"\n{len(utterances)} utterances, {reference_word_count} words")
    print(f"  {hugging_face_label:{label_width}}  WER {hugging_face_word_error_rate_percent:.2f}%  "
          f"({hugging_face_word_error_count} errors)")
    print(f"  {coreml_label:{label_width}}  WER {coreml_result.word_error_rate_percent:.2f}%  "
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

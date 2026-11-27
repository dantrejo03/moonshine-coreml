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

from moonshine_coreml.coreml.pipeline import CrossAttentionCacheTranscriber, SelfAttentionCacheTranscriber
from moonshine_coreml.versions.baseline.coreml import BaselineTranscriber
from moonshine_coreml.evaluation.evaluation import (
    RESULTS_DIRECTORY,
    evaluate_against_hugging_face,
    raise_if_hugging_face_results_are_missing,
)
from moonshine_coreml.data.librispeech import load_librispeech_test_clean_utterances

PRECISION_NAME = "float16"
LOAD_TRANSCRIBER_BY_PIPELINE_NAME = {
    "baseline": BaselineTranscriber.load,
    "cross_attention_cache": CrossAttentionCacheTranscriber.load,
    "self_attention_cache": SelfAttentionCacheTranscriber.load,
    "padded_cross_attention": SelfAttentionCacheTranscriber.load_with_padded_cross_attention_rows,
}


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--pipeline", required=True, choices=list(LOAD_TRANSCRIBER_BY_PIPELINE_NAME))
    argument_parser.add_argument("--utterance-limit", type=int, help="only use the first N utterances (quick check)")
    arguments = argument_parser.parse_args()
    raise_if_hugging_face_results_are_missing()

    utterances = load_librispeech_test_clean_utterances()[: arguments.utterance_limit]
    transcriber = LOAD_TRANSCRIBER_BY_PIPELINE_NAME[arguments.pipeline](PRECISION_NAME)
    evaluate_against_hugging_face(
        transcriber.transcribe,
        utterances,
        RESULTS_DIRECTORY / f"coreml_{arguments.pipeline}" / f"{PRECISION_NAME}.jsonl",
        label=f"Core ML {arguments.pipeline} {PRECISION_NAME}",
    )


if __name__ == "__main__":
    main()

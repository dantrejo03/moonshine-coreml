"""The full run for one model version: its float16 packages (CPU + Neural Engine, as they ship) on LibriSpeech
test-clean, against HF's full model.

Run from the top of the repo, after scripts/convert.py:
    .venv/bin/python scripts/evaluate.py --version v1_stateful | tee results/accuracy/optimized.log
    .venv/bin/python scripts/evaluate.py --version v1_stateful --utterance-limit 50   # quick

HF's transcripts come from research/compare_window_variants.py, with the paper's window. Prints both word error
rates, then every utterance whose transcript differs from HF's. There is no pass bar: the run is for reading the
differences. Per-utterance transcripts are written to results/accuracy/<version>/float16.jsonl; a quick run writes its
own file, so it doesn't replace the full run's. Utterances longer than a version takes are left out, of HF's error
rate too.
"""

import argparse

from moonshine_coreml.versions.registry import MODEL_VERSIONS
from moonshine_coreml.evaluation.evaluation import (
    ACCURACY_RESULTS_DIRECTORY,
    evaluate_against_hugging_face,
    raise_if_hugging_face_results_are_missing,
)
from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE
from moonshine_coreml.evaluation.librispeech import (
    LibriSpeechUtterance,
    load_audio_samples,
    load_librispeech_test_clean_utterances,
)

PRECISION_NAME = "float16"


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--version", required=True, choices=list(MODEL_VERSIONS))
    argument_parser.add_argument("--utterance-limit", type=int, help="only use the first N utterances (quick check)")
    arguments = argument_parser.parse_args()
    raise_if_hugging_face_results_are_missing()

    utterances = load_librispeech_test_clean_utterances()[: arguments.utterance_limit]
    model_version = MODEL_VERSIONS[arguments.version]
    utterances = drop_utterances_that_are_too_long(utterances, model_version.max_audio_sample_count)
    transcriber = model_version.load_transcriber(PRECISION_NAME)
    quick_run_suffix = "" if arguments.utterance_limit is None else f"_first_{arguments.utterance_limit}"
    evaluate_against_hugging_face(
        transcriber.transcribe,
        utterances,
        ACCURACY_RESULTS_DIRECTORY / arguments.version / f"{PRECISION_NAME}{quick_run_suffix}.jsonl",
        label=f"Core ML {arguments.version} {PRECISION_NAME}",
    )


def drop_utterances_that_are_too_long(
    utterances: list[LibriSpeechUtterance], max_audio_sample_count: int | None
) -> list[LibriSpeechUtterance]:
    if max_audio_sample_count is None:
        return utterances
    kept = [
        utterance for utterance in utterances if len(load_audio_samples(utterance.audio_path)) <= max_audio_sample_count
    ]
    print(f"Leaving out {len(utterances) - len(kept)} of {len(utterances)} utterances, longer than "
          f"{max_audio_sample_count / SAMPLE_RATE:g} s")
    return kept


if __name__ == "__main__":
    main()

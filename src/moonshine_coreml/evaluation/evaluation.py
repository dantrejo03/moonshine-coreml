"""Word error rate (WER) on LibriSpeech test-clean, for any way of transcribing audio.

    evaluate_transcriber(transcribe_audio, utterances, results_path, progress_label)  # any audio -> text function
    evaluate_encoder_window(model, tokenizer, utterances, window, results_path)       # HF generate() with a window
    find_differing_transcripts(results_path, reference_results_path)                 # two results files compared
    evaluate_against_hugging_face(transcribe_audio, utterances, results_path, label)  # both WERs and every difference
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from moonshine_coreml import REPOSITORY_ROOT
from moonshine_coreml.reference.encoder_window import (
    REFERENCE_ENCODER_WINDOW,
    EncoderWindow,
    lookahead_layer_indices,
    set_encoder_window,
)
from moonshine_coreml.reference.hugging_face_model import transcribe_with_generate
from moonshine_coreml.evaluation.librispeech import LibriSpeechUtterance, load_audio_samples
from moonshine_coreml.evaluation.text_normalization import normalize_transcript

RESULTS_DIRECTORY = REPOSITORY_ROOT / "results"
# One log per pipeline, named for what ran (optimized.log is v1_stateful), and each version's per-utterance
# transcripts in <version>/.
ACCURACY_RESULTS_DIRECTORY = RESULTS_DIRECTORY / "accuracy"
ENCODER_WINDOW_RESULTS_DIRECTORY = RESULTS_DIRECTORY / "encoder_window"
HUGGING_FACE_RESULTS_PATH = ENCODER_WINDOW_RESULTS_DIRECTORY / "comparison" / f"{REFERENCE_ENCODER_WINDOW.label}.jsonl"


def count_word_errors(reference_words: list[str], hypothesis_words: list[str]) -> int:
    """Fewest substitutions + deletions + insertions that turn the reference into the hypothesis."""
    previous_row = list(range(len(hypothesis_words) + 1))
    for reference_index, reference_word in enumerate(reference_words, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_word in enumerate(hypothesis_words, start=1):
            substitution_cost = previous_row[hypothesis_index - 1] + (reference_word != hypothesis_word)
            deletion_cost = previous_row[hypothesis_index] + 1
            insertion_cost = current_row[hypothesis_index - 1] + 1
            current_row.append(min(substitution_cost, deletion_cost, insertion_cost))
        previous_row = current_row
    return previous_row[-1]


@dataclass(frozen=True)
class TranscriptionEvaluationResult:
    utterance_count: int
    word_error_count: int
    reference_word_count: int
    seconds_taken: float

    @property
    def word_error_rate_percent(self) -> float:
        return 100 * self.word_error_count / self.reference_word_count


def evaluate_transcriber(
    transcribe_audio: Callable[[numpy.ndarray], str],
    utterances: list[LibriSpeechUtterance],
    per_utterance_results_path: Path,
    progress_label: str,
) -> TranscriptionEvaluationResult:
    """Transcribes every utterance with transcribe_audio and writes one JSON line per utterance."""
    per_utterance_results_path.parent.mkdir(parents=True, exist_ok=True)
    total_word_errors = 0
    total_reference_words = 0
    start_time = time.perf_counter()
    with per_utterance_results_path.open("w") as results_file:
        for utterance_number, utterance in enumerate(utterances, start=1):
            audio_samples = load_audio_samples(utterance.audio_path)
            hypothesis_transcript = transcribe_audio(audio_samples)
            reference_words = normalize_transcript(utterance.reference_transcript).split()
            hypothesis_words = normalize_transcript(hypothesis_transcript).split()
            word_errors = count_word_errors(reference_words, hypothesis_words)
            total_word_errors += word_errors
            total_reference_words += len(reference_words)
            results_file.write(json.dumps({
                "utterance_id": utterance.utterance_id,
                "reference_transcript": utterance.reference_transcript,
                "hypothesis_transcript": hypothesis_transcript,
                "word_errors": word_errors,
                "reference_word_count": len(reference_words),
            }) + "\n")
            if utterance_number % 250 == 0:
                print(f"  {progress_label}: {utterance_number}/{len(utterances)}, "
                      f"WER so far {100 * total_word_errors / total_reference_words:.2f}%", flush=True)
    return TranscriptionEvaluationResult(
        utterance_count=len(utterances),
        word_error_count=total_word_errors,
        reference_word_count=total_reference_words,
        seconds_taken=time.perf_counter() - start_time,
    )


def evaluate_encoder_window(
    model: MoonshineStreamingForConditionalGeneration,
    tokenizer: AutoTokenizer,
    utterances: list[LibriSpeechUtterance],
    window: EncoderWindow,
    per_utterance_results_path: Path,
) -> TranscriptionEvaluationResult:
    """Transcribes every utterance with HF's generate() and this window."""
    set_encoder_window(model, window, lookahead_layer_indices(model))
    return evaluate_transcriber(
        lambda audio_samples: transcribe_with_generate(model, tokenizer, audio_samples),
        utterances,
        per_utterance_results_path,
        progress_label=window.label,
    )


def load_per_utterance_results(per_utterance_results_path: Path) -> dict[str, dict]:
    """An evaluate_transcriber results file, by utterance id."""
    with per_utterance_results_path.open() as results_file:
        return {result["utterance_id"]: result for result in map(json.loads, results_file)}


@dataclass(frozen=True)
class TranscriptDifference:
    utterance_id: str
    reference_transcript: str  # LibriSpeech's
    first_result: dict  # one line of each results file
    second_result: dict


def find_differing_transcripts(first_results_path: Path, second_results_path: Path) -> list[TranscriptDifference]:
    """Utterances whose transcript differs between two evaluate_transcriber results files, over the utterances in the
    first. Every one of them must be in the second, which may hold more (a full run, against a quick check)."""
    first_results = load_per_utterance_results(first_results_path)
    second_results = load_per_utterance_results(second_results_path)
    missing_utterance_ids = first_results.keys() - second_results.keys()
    if missing_utterance_ids:
        raise KeyError(f"{second_results_path} is missing {len(missing_utterance_ids)} of {first_results_path}'s utterances")
    return [
        TranscriptDifference(utterance_id, first_result["reference_transcript"], first_result, second_results[utterance_id])
        for utterance_id, first_result in first_results.items()
        if first_result["hypothesis_transcript"] != second_results[utterance_id]["hypothesis_transcript"]
    ]


def raise_if_hugging_face_results_are_missing() -> None:
    if not HUGGING_FACE_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{HUGGING_FACE_RESULTS_PATH} is missing; run research/compare_window_variants.py first"
        )


def evaluate_against_hugging_face(
    transcribe_audio: Callable[[numpy.ndarray], str],
    utterances: list[LibriSpeechUtterance],
    per_utterance_results_path: Path,
    label: str,
) -> None:
    """Transcribes every utterance, then prints the word error rate next to HF's over the same utterances and every
    transcript that differs from HF's."""
    raise_if_hugging_face_results_are_missing()
    print(f"Evaluating {label} on {len(utterances)} utterances", flush=True)
    result = evaluate_transcriber(transcribe_audio, utterances, per_utterance_results_path, progress_label=label)
    print_comparison_with_hugging_face(result, utterances, per_utterance_results_path, label)


def print_comparison_with_hugging_face(
    coreml_result: TranscriptionEvaluationResult,
    utterances: list[LibriSpeechUtterance],
    per_utterance_results_path: Path,
    coreml_label: str,
) -> None:
    hugging_face_results = load_per_utterance_results(HUGGING_FACE_RESULTS_PATH)
    hugging_face_word_error_count = sum(hugging_face_results[u.utterance_id]["word_errors"] for u in utterances)
    reference_word_count = coreml_result.reference_word_count
    differences = find_differing_transcripts(per_utterance_results_path, HUGGING_FACE_RESULTS_PATH)
    hugging_face_label = "HF generate(), the paper's encoder window"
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

"""Measures Moonshine's word error rate (WER) on LibriSpeech test-clean with a chosen encoder attention window.

Shared by compare_window_variants.py, sweep_encoder_windows.py and evaluate_greedy_loop.py.

An encoder window says which neighbouring 20 ms steps each step may attend to: frames_before steps of the
past and frames_after steps of the future. frames_after only applies to the layers that were trained with
lookahead (0, 1, 4 and 5); the other layers stay past-only, keeping the model's pattern. None means unlimited.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
import soundfile
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

from download_librispeech import TEST_CLEAN_DIRECTORY
from download_model import HUGGING_FACE_MODEL_ID, HUGGING_FACE_MODEL_REVISION
from text_normalization import normalize_transcript

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 80  # 5 ms; the model splits audio into frames of this size, so input length must be a multiple
# From the model card: caps the transcript at 6.5 tokens per second of audio to stop runaway repetition.
MAX_TOKENS_PER_SECOND_OF_AUDIO = 6.5
# Stands in for "unlimited" in HF's window format; far longer than any LibriSpeech clip (about 4000 steps max).
UNLIMITED_FRAMES = 100_000


@dataclass(frozen=True)
class EncoderWindow:
    frames_before: int | None
    frames_after: int | None

    @property
    def label(self) -> str:
        before = "all" if self.frames_before is None else self.frames_before
        after = "all" if self.frames_after is None else self.frames_after
        return f"before={before}_after={after}"


@dataclass(frozen=True)
class LibriSpeechUtterance:
    utterance_id: str
    audio_path: Path
    reference_transcript: str


def load_librispeech_test_clean_utterances() -> list[LibriSpeechUtterance]:
    if not TEST_CLEAN_DIRECTORY.is_dir():
        raise FileNotFoundError(f"{TEST_CLEAN_DIRECTORY} is missing; run scripts/download_librispeech.py first")
    utterances = []
    for transcript_file in sorted(TEST_CLEAN_DIRECTORY.rglob("*.trans.txt")):
        for line in transcript_file.read_text().splitlines():
            utterance_id, reference_transcript = line.split(" ", 1)
            audio_path = transcript_file.parent / f"{utterance_id}.flac"
            utterances.append(LibriSpeechUtterance(utterance_id, audio_path, reference_transcript))
    return utterances


def load_audio_samples(audio_path: Path) -> numpy.ndarray:
    audio_samples, sample_rate = soundfile.read(audio_path, dtype="float32")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{audio_path} is {sample_rate} Hz, expected {SAMPLE_RATE}")
    return audio_samples


def load_model_and_tokenizer() -> tuple[MoonshineStreamingForConditionalGeneration, AutoTokenizer]:
    # sdpa is named explicitly: attention backends handle the window differently (flash-attention ignores it).
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        HUGGING_FACE_MODEL_ID,
        revision=HUGGING_FACE_MODEL_REVISION,
        attn_implementation="sdpa",
        dtype=torch.float32,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(HUGGING_FACE_MODEL_ID, revision=HUGGING_FACE_MODEL_REVISION)
    return model, tokenizer


def lookahead_layer_indices(model: MoonshineStreamingForConditionalGeneration) -> set[int]:
    """The layers that shipped with any future context; read once from the untouched model config."""
    shipped_windows = model.config.encoder_config.sliding_windows
    return {layer_index for layer_index, (_, right) in enumerate(shipped_windows) if right > 0}


def set_encoder_window(
    model: MoonshineStreamingForConditionalGeneration, window: EncoderWindow, lookahead_layers: set[int]
) -> None:
    """Writes the window into the encoder config, which the encoder reads on every forward pass.

    HF's format is (left, right) with step t seeing t-(left-1) .. t+(right-1), so each count is stored plus one.
    """
    frames_before = UNLIMITED_FRAMES if window.frames_before is None else window.frames_before
    frames_after = UNLIMITED_FRAMES if window.frames_after is None else window.frames_after
    model.model.encoder.config.sliding_windows = [
        [frames_before + 1, frames_after + 1 if layer_index in lookahead_layers else 0]
        for layer_index in range(model.config.encoder_config.num_hidden_layers)
    ]


def max_token_count_for_audio(sample_count: int) -> int:
    """The transcript length cap, counted the way generate()'s max_length counts it: start token included."""
    return int(sample_count / SAMPLE_RATE * MAX_TOKENS_PER_SECOND_OF_AUDIO)


def prepare_hugging_face_inputs(audio_samples: numpy.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Pads to a whole number of frames and builds the mask saying which samples are real."""
    sample_count = len(audio_samples)
    padded_sample_count = -(-sample_count // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME
    input_values = torch.zeros(1, padded_sample_count)
    input_values[0, :sample_count] = torch.from_numpy(audio_samples)
    # Always passed: without it the HF encoder skips the window entirely and attends to everything.
    attention_mask = torch.zeros(1, padded_sample_count, dtype=torch.long)
    attention_mask[0, :sample_count] = 1
    return input_values, attention_mask


def transcribe(
    model: MoonshineStreamingForConditionalGeneration, tokenizer: AutoTokenizer, audio_samples: numpy.ndarray
) -> str:
    input_values, attention_mask = prepare_hugging_face_inputs(audio_samples)
    max_length = max_token_count_for_audio(len(audio_samples))
    with torch.no_grad():
        token_ids = model.generate(input_values, attention_mask=attention_mask, max_length=max_length)
    return tokenizer.decode(token_ids[0], skip_special_tokens=True)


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
        lambda audio_samples: transcribe(model, tokenizer, audio_samples),
        utterances,
        per_utterance_results_path,
        progress_label=window.label,
    )

"""LibriSpeech test-clean (2620 read-English utterances with transcripts): loading clips and their transcripts.

scripts/download_librispeech.py downloads it once, into this layout (one folder per speaker, then per chapter):
    data/librispeech/LibriSpeech/test-clean/<speaker>/<chapter>/<speaker>-<chapter>-<utterance>.flac
    data/librispeech/LibriSpeech/test-clean/<speaker>/<chapter>/<speaker>-<chapter>.trans.txt
Each line of a .trans.txt file is "<utterance id> <TRANSCRIPT IN UPPERCASE WITHOUT PUNCTUATION>".
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
import soundfile

from moonshine_coreml import REPOSITORY_ROOT
from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE

LIBRISPEECH_DIRECTORY = REPOSITORY_ROOT / "data" / "librispeech"
TEST_CLEAN_DIRECTORY = LIBRISPEECH_DIRECTORY / "LibriSpeech" / "test-clean"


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


def select_utterances_spread_by_length(
    utterances: list[LibriSpeechUtterance], count: int
) -> list[LibriSpeechUtterance]:
    """count utterances evenly spaced from the shortest to the longest, both included."""
    utterances_by_length = sorted(utterances, key=lambda utterance: soundfile.info(utterance.audio_path).frames)
    spacing = (len(utterances_by_length) - 1) / (count - 1)
    return [utterances_by_length[round(position * spacing)] for position in range(count)]


def load_audio_samples(audio_path: Path) -> numpy.ndarray:
    audio_samples, sample_rate = soundfile.read(audio_path, dtype="float32")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{audio_path} is {sample_rate} Hz, expected {SAMPLE_RATE}")
    return audio_samples

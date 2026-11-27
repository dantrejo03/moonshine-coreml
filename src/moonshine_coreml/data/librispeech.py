"""LibriSpeech test-clean (2620 read-English utterances with transcripts): downloading it and loading clips.

Layout after download_librispeech_test_clean() (one folder per speaker, then per chapter):
    data/librispeech/LibriSpeech/test-clean/<speaker>/<chapter>/<speaker>-<chapter>-<utterance>.flac
    data/librispeech/LibriSpeech/test-clean/<speaker>/<chapter>/<speaker>-<chapter>.trans.txt
Each line of a .trans.txt file is "<utterance id> <TRANSCRIPT IN UPPERCASE WITHOUT PUNCTUATION>".
"""

import hashlib
import shutil
import ssl
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import certifi
import numpy
import soundfile

from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE

LIBRISPEECH_TEST_CLEAN_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
# From https://www.openslr.org/resources/12/md5sum.txt. Checked after download, so a corrupted
# or changed file is rejected instead of silently becoming our test set.
LIBRISPEECH_TEST_CLEAN_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
LIBRISPEECH_TEST_CLEAN_UTTERANCE_COUNT = 2620

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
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


def download_file(url: str, destination: Path) -> None:
    print(f"Downloading {url}")
    # certifi's certificates, because python.org Python on macOS does not see the system's (see requirements.txt).
    https_context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=https_context) as response, destination.open("wb") as destination_file:
        shutil.copyfileobj(response, destination_file, length=1024 * 1024)


def md5_of_file(path: Path) -> str:
    md5 = hashlib.md5()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            md5.update(block)
    return md5.hexdigest()


def extract_archive_safely(archive_path: Path, destination: Path) -> None:
    """Extracts only plain files and folders whose paths stay inside destination.

    Python 3.11.3 has no tarfile extraction filter, so the archive is checked by hand first:
    an archive entry named "../something" or a link could otherwise write outside destination.
    """
    resolved_destination = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Archive entry is not a plain file or folder: {member.name}")
            member_path = (resolved_destination / member.name).resolve()
            if not member_path.is_relative_to(resolved_destination):
                raise ValueError(f"Archive entry would land outside {destination}: {member.name}")
        archive.extractall(destination, members=members)


def download_librispeech_test_clean() -> Path:
    """Downloads into data/librispeech/. Does nothing if the extracted folder already exists."""
    if TEST_CLEAN_DIRECTORY.is_dir():
        return TEST_CLEAN_DIRECTORY

    LIBRISPEECH_DIRECTORY.mkdir(parents=True, exist_ok=True)
    archive_path = LIBRISPEECH_DIRECTORY / "test-clean.tar.gz"
    # Extract into a temporary folder and rename at the end, so an interrupted run never leaves
    # a half-extracted test-clean folder that the next run would mistake for a finished one.
    partial_extraction_directory = LIBRISPEECH_DIRECTORY / "extracting"
    shutil.rmtree(partial_extraction_directory, ignore_errors=True)

    try:
        download_file(LIBRISPEECH_TEST_CLEAN_URL, archive_path)
        actual_md5 = md5_of_file(archive_path)
        if actual_md5 != LIBRISPEECH_TEST_CLEAN_MD5:
            raise ValueError(f"MD5 mismatch for {archive_path}: expected {LIBRISPEECH_TEST_CLEAN_MD5}, got {actual_md5}")

        print("Extracting")
        extract_archive_safely(archive_path, partial_extraction_directory)
        utterance_count = len(list(partial_extraction_directory.rglob("*.flac")))
        if utterance_count != LIBRISPEECH_TEST_CLEAN_UTTERANCE_COUNT:
            raise ValueError(f"Expected {LIBRISPEECH_TEST_CLEAN_UTTERANCE_COUNT} .flac files, found {utterance_count}")

        (partial_extraction_directory / "LibriSpeech").rename(LIBRISPEECH_DIRECTORY / "LibriSpeech")
    finally:
        archive_path.unlink(missing_ok=True)
        shutil.rmtree(partial_extraction_directory, ignore_errors=True)

    return TEST_CLEAN_DIRECTORY

"""Downloads LibriSpeech test-clean (2620 read-English utterances with transcripts) into data/librispeech/.

Run from the top of the repo: .venv/bin/python scripts/download_librispeech.py
Safe to re-run: does nothing if the extracted folder already exists.
The download, checksum and folder layout are in src/moonshine_coreml/data/librispeech.py.
"""

from moonshine_coreml.data.librispeech import download_librispeech_test_clean

if __name__ == "__main__":
    test_clean_directory = download_librispeech_test_clean()
    utterance_count = len(list(test_clean_directory.rglob("*.flac")))
    speaker_count = len([path for path in test_clean_directory.iterdir() if path.is_dir()])
    print(f"LibriSpeech test-clean: {test_clean_directory}")
    print(f"  {utterance_count} utterances from {speaker_count} speakers")

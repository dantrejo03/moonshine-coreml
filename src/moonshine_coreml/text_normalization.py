"""Normalizes transcripts before they are compared word by word, so only real word mistakes count as errors.

Uses Whisper's English normalizer, the same one the Open ASR leaderboard applies, which is where
Moonshine's published WER numbers come from. Using the same normalizer keeps our WER comparable to theirs.
It lowercases, removes punctuation, spells out numbers consistently and maps British spellings to American.
Apply it to both sides: the model's output ("Hello, world.") and the LibriSpeech transcript ("HELLO WORLD").

    from moonshine_coreml.text_normalization import normalize_transcript
    normalize_transcript("He counselled 2 men.")  # -> "he counseled 2 men"
"""

import json
from functools import cache

from huggingface_hub import hf_hub_download
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

# The normalizer code is in transformers; its British-to-American spelling table ships with the Whisper
# models. Pinned to a commit for the same reason as the Moonshine model: a later push cannot change our scores.
WHISPER_SPELLING_TABLE_MODEL_ID = "openai/whisper-tiny"
WHISPER_SPELLING_TABLE_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
WHISPER_SPELLING_TABLE_FILE_NAME = "normalizer.json"


@cache
def load_english_text_normalizer() -> EnglishTextNormalizer:
    spelling_table_path = hf_hub_download(
        WHISPER_SPELLING_TABLE_MODEL_ID,
        WHISPER_SPELLING_TABLE_FILE_NAME,
        revision=WHISPER_SPELLING_TABLE_REVISION,
    )
    with open(spelling_table_path) as spelling_table_file:
        british_to_american_spellings = json.load(spelling_table_file)
    return EnglishTextNormalizer(british_to_american_spellings)


def normalize_transcript(transcript: str) -> str:
    return load_english_text_normalizer()(transcript)


# Shows what the normalizer does: .venv/bin/python -m moonshine_coreml.text_normalization
if __name__ == "__main__":
    examples = [
        ("Model output", "Stuff it into you, his belly counselled him."),
        ("LibriSpeech transcript", "STUFF IT INTO YOU HIS BELLY COUNSELLED HIM"),
        ("Numbers", "He paid twenty-five dollars on the 3rd of May."),
        ("Contractions", "It's what we'd've done, Mr. Smith."),
    ]
    for label, transcript in examples:
        print(f"{label}:\n  {transcript!r}\n  -> {normalize_transcript(transcript)!r}")

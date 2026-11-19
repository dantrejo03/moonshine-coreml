"""Downloads Moonshine Streaming Tiny and its tokenizer, pinned to one exact commit, into the Hugging Face cache.

Run from the top of the repo: .venv/bin/python scripts/download_model.py
Safe to re-run: files already in the cache are not downloaded again.

Other scripts load the model and tokenizer with the same pinned values:
    from download_model import HUGGING_FACE_MODEL_ID, HUGGING_FACE_MODEL_REVISION
    MoonshineStreamingForConditionalGeneration.from_pretrained(HUGGING_FACE_MODEL_ID, revision=HUGGING_FACE_MODEL_REVISION)
    AutoTokenizer.from_pretrained(HUGGING_FACE_MODEL_ID, revision=HUGGING_FACE_MODEL_REVISION)
"""

from pathlib import Path

from huggingface_hub import snapshot_download

HUGGING_FACE_MODEL_ID = "UsefulSensors/moonshine-streaming-tiny"
# A commit hash, not "main", so a later push to the model repo cannot change what gets converted.
# To move to a newer version, copy a hash from the repo's "Files and versions" history on huggingface.co.
HUGGING_FACE_MODEL_REVISION = "f8e9dfd8c562c257c151a907b7b7f2fe8ff8511a"

# Only what from_pretrained reads; the model repo holds other files this project does not use.
# The tokenizer turns the token IDs the model outputs into text; the model itself never sees text.
MODEL_FILE_NAMES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
]


def download_model() -> Path:
    snapshot_directory = Path(
        snapshot_download(
            repo_id=HUGGING_FACE_MODEL_ID,
            revision=HUGGING_FACE_MODEL_REVISION,
            allow_patterns=MODEL_FILE_NAMES,
        )
    )
    missing_file_names = [name for name in MODEL_FILE_NAMES if not (snapshot_directory / name).is_file()]
    if missing_file_names:
        raise FileNotFoundError(f"{snapshot_directory} is missing {missing_file_names}")
    return snapshot_directory


if __name__ == "__main__":
    snapshot_directory = download_model()
    print(f"{HUGGING_FACE_MODEL_ID} @ {HUGGING_FACE_MODEL_REVISION[:8]}: {snapshot_directory}")
    for name in MODEL_FILE_NAMES:
        print(f"  {name}: {(snapshot_directory / name).stat().st_size / 1e6:.2f} MB")

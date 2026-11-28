"""Downloads Moonshine Streaming Tiny and its tokenizer, pinned to one exact commit, into the Hugging Face cache.

Run from the top of the repo: .venv/bin/python scripts/download_model.py
Safe to re-run: files already in the cache are not downloaded again.
The pinned model ID and revision live in src/moonshine_coreml/reference/hugging_face_model.py.
"""

from moonshine_coreml.reference.hugging_face_model import (
    HUGGING_FACE_MODEL_ID,
    HUGGING_FACE_MODEL_REVISION,
    MODEL_FILE_NAMES,
    download_model,
)

if __name__ == "__main__":
    snapshot_directory = download_model()
    print(f"{HUGGING_FACE_MODEL_ID} @ {HUGGING_FACE_MODEL_REVISION[:8]}: {snapshot_directory}")
    for name in MODEL_FILE_NAMES:
        print(f"  {name}: {(snapshot_directory / name).stat().st_size / 1e6:.2f} MB")

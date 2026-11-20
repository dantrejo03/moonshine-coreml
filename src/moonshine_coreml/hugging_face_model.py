"""The Hugging Face Moonshine Streaming Tiny model, pinned to one exact commit, and its generate() reference.

    from moonshine_coreml.hugging_face_model import load_model_and_tokenizer, transcribe_with_generate
    model, tokenizer = load_model_and_tokenizer()
    transcribe_with_generate(model, tokenizer, audio_samples)  # needs the window set first; see encoder_window.py
"""

from pathlib import Path

import numpy
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration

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

# From the model's generation_config.json (decoder_start_token_id, eos_token_id), as fixed numbers so the Swift
# loop can use the same ones. tests/pytorch/test_decoder.py checks them against the config.
START_OF_TRANSCRIPT_TOKEN_ID = 1
END_OF_TRANSCRIPT_TOKEN_ID = 2

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 80  # 5 ms; the model splits audio into frames of this size, so input length must be a multiple
# From the model card: caps the transcript at 6.5 tokens per second of audio to stop runaway repetition.
MAX_TOKENS_PER_SECOND_OF_AUDIO = 6.5


def download_model() -> Path:
    """Downloads into the Hugging Face cache. Files already in the cache are not downloaded again."""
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


def load_model_and_tokenizer() -> tuple[MoonshineStreamingForConditionalGeneration, AutoTokenizer]:
    # sdpa is named explicitly: attention backends handle the window differently (flash-attention ignores it).
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        HUGGING_FACE_MODEL_ID,
        revision=HUGGING_FACE_MODEL_REVISION,
        attn_implementation="sdpa",
        dtype=torch.float32,
    ).eval()
    return model, load_tokenizer()


def load_tokenizer() -> AutoTokenizer:
    """Turns token ids into text. Loads on its own for code that runs the Core ML packages without the PyTorch model."""
    return AutoTokenizer.from_pretrained(HUGGING_FACE_MODEL_ID, revision=HUGGING_FACE_MODEL_REVISION)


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


def generate_token_ids(model: MoonshineStreamingForConditionalGeneration, audio_samples: numpy.ndarray) -> list[int]:
    """generate()'s token ids for one clip: the start token, then its picks, ending with the end token unless the
    length cap stopped it first."""
    input_values, attention_mask = prepare_hugging_face_inputs(audio_samples)
    max_length = max_token_count_for_audio(len(audio_samples))
    with torch.no_grad():
        token_ids = model.generate(input_values, attention_mask=attention_mask, max_length=max_length)
    return token_ids[0].tolist()


def transcribe_with_generate(
    model: MoonshineStreamingForConditionalGeneration, tokenizer: AutoTokenizer, audio_samples: numpy.ndarray
) -> str:
    return tokenizer.decode(generate_token_ids(model, audio_samples), skip_special_tokens=True)

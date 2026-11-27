"""Converts the self-attention cached decoder to Core ML, at float16 (ships) and float32 (test instrument). The encoder
and the cross-attention cache builder are the earlier stages' packages, unchanged: run
scripts/models/convert_model.py --model baseline and scripts/convert_cross_attention_cache.py for them.

    .venv/bin/python scripts/convert_self_attention_cache.py

Writes models/self_attention_cache/self_attention_cached_decoder_{float16,float32}.mlpackage.
"""

import time

from moonshine_coreml.coreml.conversion import (
    SELF_ATTENTION_CACHE_MODELS_DIRECTORY,
    convert_self_attention_cached_decoder,
)
from moonshine_coreml.coreml_tools.conversion import PRECISIONS, package_path, package_size_megabytes
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.self_attention_cache import SelfAttentionCachedDecoder


def main() -> None:
    model, _ = load_model_and_tokenizer()
    self_attention_cached_decoder = SelfAttentionCachedDecoder(model).eval()
    SELF_ATTENTION_CACHE_MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        path = package_path(SELF_ATTENTION_CACHE_MODELS_DIRECTORY, "self_attention_cached_decoder", precision_name)
        start_time = time.perf_counter()
        convert_self_attention_cached_decoder(self_attention_cached_decoder, precision).save(str(path))
        print(f"{path.name}: {package_size_megabytes(path):.0f} MB, converted in {time.perf_counter() - start_time:.0f} s")


if __name__ == "__main__":
    main()

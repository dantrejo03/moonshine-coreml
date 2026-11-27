"""Converts the cross-attention cache builder and cached decoder to Core ML, at float16 (ships) and float32 (test
instrument). The encoder is the baseline's package, unchanged: run scripts/models/convert_model.py --model baseline
for it.

    .venv/bin/python scripts/convert_cross_attention_cache.py   # about 1 min

Writes models/cross_attention_cache/{cross_attention_cache_builder,cross_attention_cached_decoder}_{float16,float32}
.mlpackage.
"""

import time

from moonshine_coreml.coreml.conversion import (
    CROSS_ATTENTION_CACHE_MODELS_DIRECTORY,
    convert_cross_attention_cache_builder,
    convert_cross_attention_cached_decoder,
)
from moonshine_coreml.coreml_tools.conversion import PRECISIONS, package_path, package_size_megabytes
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.cross_attention_cache import CrossAttentionCacheBuilder, CrossAttentionCachedDecoder


def main() -> None:
    model, _ = load_model_and_tokenizer()
    cross_attention_cache_builder = CrossAttentionCacheBuilder(model).eval()
    cross_attention_cached_decoder = CrossAttentionCachedDecoder(model).eval()
    CROSS_ATTENTION_CACHE_MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        for convert, module, model_name in [
            (convert_cross_attention_cache_builder, cross_attention_cache_builder, "cross_attention_cache_builder"),
            (convert_cross_attention_cached_decoder, cross_attention_cached_decoder, "cross_attention_cached_decoder"),
        ]:
            path = package_path(CROSS_ATTENTION_CACHE_MODELS_DIRECTORY, model_name, precision_name)
            start_time = time.perf_counter()
            convert(module, precision).save(str(path))
            print(
                f"{path.name}: {package_size_megabytes(path):.0f} MB, "
                f"converted in {time.perf_counter() - start_time:.0f} s"
            )


if __name__ == "__main__":
    main()

"""Converts the cross-attention cache builder and the self-attention cached decoder with the cross-attention cache's rows
padded from 40 numbers to 64, at float16 (ships) and float32 (test instrument). The encoder is the baseline's package,
unchanged: run scripts/models/convert_model.py --model baseline for it.

    .venv/bin/python scripts/convert_padded_cross_attention.py

Writes models/padded_cross_attention/{padded_cross_attention_cache_builder,padded_cross_attention_decoder}_{float16,
float32}.mlpackage.
"""

import time

from moonshine_coreml.coreml.conversion import (
    PADDED_CROSS_ATTENTION_MODELS_DIRECTORY,
    convert_cross_attention_cache_builder,
    convert_self_attention_cached_decoder,
)
from moonshine_coreml.coreml_tools.conversion import PRECISIONS, package_path, package_size_megabytes
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.cross_attention_cache import (
    PADDED_CROSS_ATTENTION_ROW_WIDTH,
    PaddedCrossAttentionCacheBuilder,
)
from moonshine_coreml.pytorch.self_attention_cache import SelfAttentionCachedDecoder


def main() -> None:
    model, _ = load_model_and_tokenizer()
    padded_cross_attention_cache_builder = PaddedCrossAttentionCacheBuilder(model).eval()
    self_attention_cached_decoder = SelfAttentionCachedDecoder(model).eval()
    PADDED_CROSS_ATTENTION_MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        start_time = time.perf_counter()
        converted_models = {
            "padded_cross_attention_cache_builder": convert_cross_attention_cache_builder(
                padded_cross_attention_cache_builder, precision
            ),
            "padded_cross_attention_decoder": convert_self_attention_cached_decoder(
                self_attention_cached_decoder, precision, PADDED_CROSS_ATTENTION_ROW_WIDTH
            ),
        }
        for model_name, converted_model in converted_models.items():
            path = package_path(PADDED_CROSS_ATTENTION_MODELS_DIRECTORY, model_name, precision_name)
            converted_model.save(str(path))
            print(f"{path.name}: {package_size_megabytes(path):.0f} MB")
        print(f"{precision_name} converted in {time.perf_counter() - start_time:.0f} s")


if __name__ == "__main__":
    main()

"""Converts the baseline encoder and decoder to Core ML, at float16 (ships) and float32 (test instrument).

    .venv/bin/python scripts/convert_baseline.py   # about 1 min

Writes models/baseline/{encoder,decoder}_{float16,float32}.mlpackage.
"""

import time

from moonshine_coreml.coreml.conversion import (
    BASELINE_MODELS_DIRECTORY,
    PRECISIONS,
    convert_decoder,
    convert_encoder,
    decoder_package_path,
    encoder_package_path,
)
from moonshine_coreml.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.decoder import BaselineDecoder
from moonshine_coreml.pytorch.encoder import BaselineEncoder


def package_size_megabytes(package_path) -> float:
    return sum(file.stat().st_size for file in package_path.rglob("*") if file.is_file()) / 1e6


def main() -> None:
    model, _ = load_model_and_tokenizer()
    baseline_encoder, baseline_decoder = BaselineEncoder(model).eval(), BaselineDecoder(model).eval()
    BASELINE_MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        for convert, module, package_path in [
            (convert_encoder, baseline_encoder, encoder_package_path(precision_name)),
            (convert_decoder, baseline_decoder, decoder_package_path(precision_name)),
        ]:
            start_time = time.perf_counter()
            convert(module, precision).save(str(package_path))
            print(
                f"{package_path.name}: {package_size_megabytes(package_path):.0f} MB, "
                f"converted in {time.perf_counter() - start_time:.0f} s"
            )


if __name__ == "__main__":
    main()

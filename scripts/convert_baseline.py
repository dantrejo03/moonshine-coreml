"""Converts the baseline encoder and decoder to Core ML, at float16 (ships) and float32 (test instrument).

    .venv/bin/python scripts/convert_baseline.py   # about 1 min

Writes models/baseline/{encoder,decoder}_{float16,float32}.mlpackage.
"""

import time

from moonshine_coreml.coreml.conversion import BASELINE_MODELS_DIRECTORY, convert_decoder, convert_encoder
from moonshine_coreml.coreml_tools.conversion import PRECISIONS, package_path, package_size_megabytes
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.decoder import BaselineDecoder
from moonshine_coreml.pytorch.encoder import BaselineEncoder


def main() -> None:
    model, _ = load_model_and_tokenizer()
    baseline_encoder, baseline_decoder = BaselineEncoder(model).eval(), BaselineDecoder(model).eval()
    BASELINE_MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        for convert, module, model_name in [
            (convert_encoder, baseline_encoder, "encoder"),
            (convert_decoder, baseline_decoder, "decoder"),
        ]:
            path = package_path(BASELINE_MODELS_DIRECTORY, model_name, precision_name)
            start_time = time.perf_counter()
            convert(module, precision).save(str(path))
            print(
                f"{path.name}: {package_size_megabytes(path):.0f} MB, "
                f"converted in {time.perf_counter() - start_time:.0f} s"
            )


if __name__ == "__main__":
    main()

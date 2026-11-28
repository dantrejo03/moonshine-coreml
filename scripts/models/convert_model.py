"""Converts one model version to Core ML, at float16 (ships) and float32 (test instrument).

    .venv/bin/python scripts/models/convert_model.py --model v1

Writes models/<version>/<package name>_{float16,float32}.mlpackage. A version's packages are defined in its file in
src/moonshine_coreml/versions/<version>/coreml.py, and listed in versions/registry.py. The stages have their own
convert_ scripts.
"""

import argparse
import time

from moonshine_coreml.coreml_tools.conversion import PRECISIONS, package_path, package_size_megabytes
from moonshine_coreml.versions.registry import MODEL_VERSIONS
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--model", required=True, choices=list(MODEL_VERSIONS))
    model_version = MODEL_VERSIONS[argument_parser.parse_args().model]

    model, _ = load_model_and_tokenizer()
    model_version.packages_directory.mkdir(parents=True, exist_ok=True)
    for precision_name, precision in PRECISIONS.items():
        start_time = time.perf_counter()
        for package_name, converted_model in model_version.convert_packages(model, precision).items():
            path = package_path(model_version.packages_directory, package_name, precision_name)
            converted_model.save(str(path))
            print(f"{path.name}: {package_size_megabytes(path):.2f} MB")
        print(f"{precision_name} converted in {time.perf_counter() - start_time:.0f} s")


if __name__ == "__main__":
    main()

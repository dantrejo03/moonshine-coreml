"""One file per model version in pytorch/models/: its Core ML packages, what goes in and out, and how they join.

MODEL_VERSIONS is every version, by the name scripts/models/ take. Each version's file has:
  PACKAGES_DIRECTORY                  where its packages are saved
  convert_packages(model, precision)  its packages, by package name
  load_transcriber(precision_name)    the saved packages joined: audio in, text out
"""

from types import ModuleType

from moonshine_coreml.coreml.models import v1, v1_encoder4

MODEL_VERSIONS: dict[str, ModuleType] = {"v1": v1, "v1_encoder4": v1_encoder4}

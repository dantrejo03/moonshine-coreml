"""One file per model version: its Core ML packages, what goes in and out, and how they join. Baseline's file is
versions/baseline/coreml.py; V1's are here.

MODEL_VERSIONS is every version, by the name scripts/models/ take. Each version's file has:
  PACKAGES_DIRECTORY                  where its packages are saved
  convert_packages(model, precision)  its packages, by package name
  load_transcriber(precision_name)    the saved packages joined: audio in, text out
  MAX_AUDIO_SAMPLE_COUNT              the longest audio it takes, if that isn't 35 s
"""

from types import ModuleType

from moonshine_coreml.coreml.models import v1, v1_encoder4, v1_stateful, v1_stateful_cross_cache
from moonshine_coreml.versions.baseline import coreml as baseline

MODEL_VERSIONS: dict[str, ModuleType] = {
    "baseline": baseline,
    "v1": v1,
    "v1_encoder4": v1_encoder4,
    "v1_stateful": v1_stateful,
    "v1_stateful_cross_cache": v1_stateful_cross_cache,
}

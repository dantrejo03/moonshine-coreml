"""Loading converted packages on the Mac. Nothing here knows a model version.

Which processors run a model is chosen here, at load time, not at conversion:
  float32  CPU only: the test instrument. The CPU computes float32 exactly as asked, so this checks the conversion.
  float16  CPU and Neural Engine: what the watch app will load. Core ML still decides per operation whether the
           Neural Engine or the CPU runs it, so this measures accuracy on whatever this Mac picks.
"""

from pathlib import Path

import coremltools

from moonshine_coreml.coreml_tools.conversion import package_path

COMPUTE_UNITS_BY_PRECISION = {
    "float32": coremltools.ComputeUnit.CPU_ONLY,
    "float16": coremltools.ComputeUnit.CPU_AND_NE,
}


def load_package(
    models_directory: Path, model_name: str, precision_name: str, conversion_script_name: str
) -> coremltools.models.MLModel:
    path = package_path(models_directory, model_name, precision_name)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/{conversion_script_name} first")
    return coremltools.models.MLModel(str(path), compute_units=COMPUTE_UNITS_BY_PRECISION[precision_name])


def input_shape(model: coremltools.models.MLModel, input_name: str) -> tuple[int, ...]:
    """A fixed-shape input's shape, as the package declares it."""
    for model_input in model.get_spec().description.input:
        if model_input.name == input_name:
            return tuple(model_input.type.multiArrayType.shape)
    raise ValueError(f"the model has no input named {input_name}")

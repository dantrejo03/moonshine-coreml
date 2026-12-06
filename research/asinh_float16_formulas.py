"""How the Core ML asinh replacement in coreml_tools/conversion.py was derived, step by step, and that it works.

Three formulas:

  1. Textbook:      log(y + sqrt(y^2 + 1))
  2. Odd symmetry:  sign(y) * log(|y| + sqrt(y^2 + 1))         (the first replacement, 2026-11-19)
  3. Shipped:       a power series below 0.5, formula 2 above   (since 2026-11-23; torch.asinh through our op)

Each is converted with the project's convert_module (float16, watchOS 11) and run on every float16 value the embedder
can produce, |y| <= k * sqrt(80). There are about 36,000 of them, so this checks every possible input, not a sample.
The reference is float64 arcsinh rounded to float16: the best answer float16 can hold. Errors are counted in float16
ulps (units in the last place: the spacing between neighboring float16 numbers at the reference value).

Formula 3's power series is derived first, in float64 with no Core ML: how many terms it needs at the 0.5 cutoff.
"""

import math

import coremltools
import numpy
import torch
from coremltools.models.compute_device import MLNeuralEngineComputeDevice
from coremltools.models.compute_plan import MLComputePlan

from moonshine_coreml.coreml_tools.conversion import ASINH_SERIES_LIMIT, PRECISIONS, convert_module
from moonshine_coreml.reference.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.versions.v1.pytorch_support import AUDIO_FRAME_COUNT

# HF's learned asinh input scale (embedder.comp), the same value swift/Transcription/V1/EmbedderAccelerate.swift uses.
ASINH_INPUT_SCALE = 0.6448327898979187
# Each frame is divided by its root mean square, so no sample can exceed sqrt(SAMPLES_PER_FRAME) in magnitude.
LARGEST_INPUT_MAGNITUDE = ASINH_INPUT_SCALE * math.sqrt(SAMPLES_PER_FRAME)

# The inputs fill four blocks the size of V1's embedder output, [1, 80, 4, 7000], padded at the end with zeros. Core ML
# picks devices by estimated cost (guide section 5.3), and for small inputs the CPU is cheaper: for the 35,721 inputs
# alone, or formula 1 at [1, 80, 1, 7000], no operation went to the Neural Engine. At this size every formula's do.
NEURAL_ENGINE_INPUT_SHAPE = (1, SAMPLES_PER_FRAME, 4, AUDIO_FRAME_COUNT)

COMPUTE_UNITS = {"CPU": coremltools.ComputeUnit.CPU_ONLY, "Neural Engine": coremltools.ComputeUnit.CPU_AND_NE}
# Ranges of |y| to report separately. Small |y| comes from near-silent frames, where formula 2 failed.
MAGNITUDE_RANGES = [(0.0, 2**-10), (2**-10, 2**-5), (2**-5, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0),
                    (2.0, LARGEST_INPUT_MAGNITUDE)]


class TextbookAsinh(torch.nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.log(values + torch.sqrt(values * values + 1))


class OddSymmetryAsinh(torch.nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sign(values) * torch.log(values.abs() + torch.sqrt(values * values + 1))


class ShippedAsinh(torch.nn.Module):
    """torch.asinh, which convert_module translates with the asinh op registered in coreml_tools/conversion.py."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.asinh(values)


FORMULAS = {
    "1. Textbook": TextbookAsinh(),
    "2. Odd symmetry": OddSymmetryAsinh(),
    "3. Shipped (series below 0.5)": ShippedAsinh(),
}


def every_float16_input() -> numpy.ndarray:
    """Every finite float16 value with |y| <= LARGEST_INPUT_MAGNITUDE, negative and positive, ascending."""
    all_bit_patterns = numpy.arange(2**16, dtype=numpy.uint32).astype(numpy.uint16)
    all_values = all_bit_patterns.view(numpy.float16)
    finite_values = all_values[numpy.isfinite(all_values)]
    in_range = numpy.abs(finite_values.astype(numpy.float64)) <= LARGEST_INPUT_MAGNITUDE
    return numpy.unique(finite_values[in_range])  # unique also merges +0 and -0


def errors_in_float16_ulps(outputs: numpy.ndarray, inputs: numpy.ndarray) -> numpy.ndarray:
    """How far each output is from float64 arcsinh rounded to float16, in units of that reference's float16 spacing."""
    reference = numpy.arcsinh(inputs.astype(numpy.float64)).astype(numpy.float16)
    spacing = numpy.spacing(numpy.abs(reference)).astype(numpy.float64)
    return numpy.abs(outputs.astype(numpy.float64) - reference.astype(numpy.float64)) / spacing


def print_power_series_derivation() -> None:
    """asinh(y) = sum over n of (-1)^n (2n)! / (4^n (n!)^2 (2n + 1)) y^(2n+1). The series alternates and its terms
    shrink for |y| < 1, so stopping after a term leaves an error below the first term left out. That is largest at the
    cutoff, so the cutoff decides how many terms are needed."""
    def coefficient(term_index: int) -> float:
        return ((-1) ** term_index * math.factorial(2 * term_index)
                / (4**term_index * math.factorial(term_index) ** 2 * (2 * term_index + 1)))

    cutoff = ASINH_SERIES_LIMIT
    half_ulp_at_cutoff = float(numpy.spacing(numpy.float16(math.asinh(cutoff)))) / 2
    print(f"Power series at the cutoff y = {cutoff}: asinh({cutoff}) = {math.asinh(cutoff):.6f}, where float16 numbers "
          f"are {2 * half_ulp_at_cutoff:.2e} apart (half: {half_ulp_at_cutoff:.2e})")
    print(f"  {'terms':>5}  {'last coefficient':>16}  {'error at cutoff':>15}  below half a float16 spacing?")
    for term_count in range(1, 6):
        series_value = sum(coefficient(index) * cutoff ** (2 * index + 1) for index in range(term_count))
        error = abs(series_value - math.asinh(cutoff))
        print(f"  {term_count:>5}  {coefficient(term_count - 1):>16.6f}  {error:>15.2e}  "
              f"{'yes' if error < half_ulp_at_cutoff else 'no'}")
    print("  The shipped series keeps 4 terms: y - y^3/6 + 3y^5/40 - 15y^7/336.\n")


def raise_unless_all_on_neural_engine(model: coremltools.models.MLModel) -> str:
    """Core ML may run any operation on the CPU instead, even given CPU_AND_NE. Then the Neural Engine column would be
    the CPU's, so this stops the run. Returns how many operations the plan puts on the Neural Engine."""
    compute_plan = MLComputePlan.load_from_path(
        model.get_compiled_model_path(), compute_units=COMPUTE_UNITS["Neural Engine"])
    operations = [operation for operation in compute_plan.model_structure.program.functions["main"].block.operations
                  if operation.operator_name != "const"]
    on_neural_engine = 0
    for operation in operations:
        usage = compute_plan.get_compute_device_usage_for_mlprogram_operation(operation)
        if usage is not None and isinstance(usage.preferred_compute_device, MLNeuralEngineComputeDevice):
            on_neural_engine += 1
    if on_neural_engine != len(operations):
        raise RuntimeError(f"only {on_neural_engine} of {len(operations)} operations are planned on the Neural Engine")
    return f"all {len(operations)} operations planned on the Neural Engine"


def lay_out_for_neural_engine(inputs: numpy.ndarray) -> numpy.ndarray:
    """inputs in NEURAL_ENGINE_INPUT_SHAPE, padded at the end with zeros."""
    padded_inputs = numpy.zeros(math.prod(NEURAL_ENGINE_INPUT_SHAPE), dtype=numpy.float16)
    padded_inputs[: len(inputs)] = inputs
    return padded_inputs.reshape(NEURAL_ENGINE_INPUT_SHAPE)


def convert_formula(formula: torch.nn.Module, input_shape: tuple[int, ...]) -> coremltools.models.MLModel:
    example_inputs = (torch.zeros(input_shape),)
    return convert_module(
        formula,
        example_inputs,
        inputs=[coremltools.TensorType(name="values", shape=input_shape, dtype=numpy.float16)],
        outputs=[coremltools.TensorType(name="asinh_values", dtype=numpy.float16)],
        precision=PRECISIONS["float16"],
    )


def print_errors_by_magnitude(formula_name: str, outputs_by_compute_unit: dict[str, numpy.ndarray],
                              inputs: numpy.ndarray) -> None:
    magnitudes = numpy.abs(inputs.astype(numpy.float64))
    print(f"{formula_name}: largest error in float16 ulps, by |y| (negative y in brackets)")
    print(f"  {'|y| range':>17}  {'inputs':>6}" + "".join(f"  {name:>20}" for name in outputs_by_compute_unit))
    errors_by_compute_unit = {name: errors_in_float16_ulps(outputs, inputs)
                              for name, outputs in outputs_by_compute_unit.items()}
    for lower, upper in MAGNITUDE_RANGES:
        is_last_range = upper == MAGNITUDE_RANGES[-1][1]
        in_range = (magnitudes >= lower) & ((magnitudes <= upper) if is_last_range else (magnitudes < upper))
        row = f"  {f'{lower:.4g} to {upper:.4g}':>17}  {int(in_range.sum()):>6}"
        for errors in errors_by_compute_unit.values():
            positive_worst = errors[in_range & (inputs >= 0)].max()
            negative_worst = errors[in_range & (inputs < 0)].max()
            row += f"  {f'{positive_worst:.3g} [{negative_worst:.3g}]':>20}"
        print(row)
    for name, errors in errors_by_compute_unit.items():
        worst_index = int(errors.argmax())
        within_one_ulp = float((errors <= 1).mean()) * 100
        print(f"  {name}: {within_one_ulp:.2f}% within 1 ulp; worst {errors[worst_index]:.3g} ulps at "
              f"y = {float(inputs[worst_index]):.6g} (gave {float(outputs_by_compute_unit[name][worst_index]):.6g}, "
              f"asinh is {math.asinh(float(inputs[worst_index])):.6g})")


def main() -> None:
    print_power_series_derivation()

    inputs = every_float16_input()
    print(f"Every float16 input with |y| <= {LARGEST_INPUT_MAGNITUDE:.4f}: {len(inputs)} values\n")

    laid_out_inputs = lay_out_for_neural_engine(inputs)

    for formula_name, formula in FORMULAS.items():
        model = convert_formula(formula, laid_out_inputs.shape)
        neural_engine_plan = raise_unless_all_on_neural_engine(model)
        outputs_by_compute_unit = {}
        for compute_unit_name, compute_unit in COMPUTE_UNITS.items():
            compiled_model = coremltools.models.CompiledMLModel(
                model.get_compiled_model_path(), compute_units=compute_unit)
            prediction = compiled_model.predict({"values": laid_out_inputs})
            outputs = prediction["asinh_values"].reshape(-1)[: len(inputs)]
            outputs_by_compute_unit[compute_unit_name] = outputs.astype(numpy.float16)
        print_errors_by_magnitude(formula_name, outputs_by_compute_unit, inputs)
        print(f"  {neural_engine_plan}\n")


if __name__ == "__main__":
    main()

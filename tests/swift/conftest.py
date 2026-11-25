"""The app's Swift (swift/Transcription), compiled once per test run into one program the tests call."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy
import pytest

from moonshine_coreml.coreml.conversion import BASELINE_MODELS_DIRECTORY, package_path
from moonshine_coreml.coreml.models import v1
from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.librispeech import REPOSITORY_ROOT
from moonshine_coreml.pytorch.models.v1 import AUDIO_FRAME_COUNT

SWIFT_SOURCE_PATHS = [
    *sorted((REPOSITORY_ROOT / "swift" / "Transcription").glob("*.swift")),
    REPOSITORY_ROOT / "tests" / "swift" / "SwiftTestCommand.swift",
]
# The packages the app bundles.
APP_PACKAGE_PATHS = [
    package_path(BASELINE_MODELS_DIRECTORY, "encoder", "float16"),
    package_path(BASELINE_MODELS_DIRECTORY, "decoder", "float16"),
    package_path(v1.PACKAGES_DIRECTORY, v1.ENCODER4_CACHED_PACKAGE_NAME, "float16"),
    package_path(v1.PACKAGES_DIRECTORY, v1.DECODER_PACKAGE_NAME, "float16"),
]


@dataclass(frozen=True)
class EmbedderRun:
    normalized_audio_frames: numpy.ndarray  # float32 [AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME]
    asinh_input_scale: float


@dataclass(frozen=True)
class SwiftPrograms:
    executable_path: Path
    compiled_models_directory: Path

    def _run(self, *arguments: str | Path) -> str:
        return subprocess.run([self.executable_path, *arguments], check=True, capture_output=True, text=True).stdout

    def _run_on_values(self, component: str, input_values: numpy.ndarray, output_path: Path) -> str:
        input_path = output_path.with_name("input.f32")
        input_values.astype("<f4").tofile(input_path)
        return self._run(component, input_path, output_path)

    def embed(self, audio_samples: numpy.ndarray, output_path: Path) -> EmbedderRun:
        printed_scale = self._run_on_values("embed", audio_samples, output_path)
        frames = numpy.fromfile(output_path, dtype="<f4").reshape(AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
        return EmbedderRun(frames, float(printed_scale))

    def reformat(self, normalized_audio_frames: numpy.ndarray, output_path: Path) -> numpy.ndarray:
        """float16 [1, SAMPLES_PER_FRAME, 1, AUDIO_FRAME_COUNT]."""
        self._run_on_values("reformat", normalized_audio_frames, output_path)
        return numpy.fromfile(output_path, dtype="<f2").reshape(1, SAMPLES_PER_FRAME, 1, AUDIO_FRAME_COUNT)

    def plan(self, largest_frame_count: int) -> list[list[tuple[int, int]]]:
        """For each frame count from 1, its chunks: (first frame, how many are kept)."""
        plans = []
        for line in self._run("plan", str(largest_frame_count)).splitlines():
            numbers = [int(number) for number in line.split()]
            plans.append(list(zip(numbers[::2], numbers[1::2], strict=True)))
        return plans

    def run_with_models(
        self, component: str, model_version: str, audio_and_output_paths: list[tuple[Path, Path]]
    ) -> None:
        paths = [path for pair in audio_and_output_paths for path in pair]
        self._run(component, model_version, self.compiled_models_directory, *paths)


@pytest.fixture(scope="session")
def swift_programs(tmp_path_factory) -> SwiftPrograms:
    directory = tmp_path_factory.mktemp("swift")
    executable_path = directory / "swift_test"
    compiler_options = ["-swift-version", "6", "-O", "-parse-as-library", "-o", executable_path]
    run_or_fail(["xcrun", "swiftc", *compiler_options, *SWIFT_SOURCE_PATHS])
    compiled_models_directory = directory / "models"
    compiled_models_directory.mkdir()
    for path in APP_PACKAGE_PATHS:
        run_or_fail(["xcrun", "coremlcompiler", "compile", path, compiled_models_directory])
    return SwiftPrograms(executable_path, compiled_models_directory)


def run_or_fail(command: list[str | Path]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        pytest.fail(f"{command[1]} failed:\n{completed.stdout}{completed.stderr}")

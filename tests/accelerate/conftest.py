"""The Swift components, compiled once per test run into one program the tests call."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy
import pytest

from moonshine_coreml.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.librispeech import REPOSITORY_ROOT
from moonshine_coreml.pytorch.models.v1 import AUDIO_FRAME_COUNT

SWIFT_SOURCE_PATHS = [
    *sorted((REPOSITORY_ROOT / "swift").glob("*.swift")),
    REPOSITORY_ROOT / "tests" / "accelerate" / "AccelerateTestCommand.swift",
]


@dataclass(frozen=True)
class EmbedderRun:
    normalized_audio_frames: numpy.ndarray  # float32 [AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME]
    asinh_input_scale: float


@dataclass(frozen=True)
class AcceleratePrograms:
    executable_path: Path

    def _run(self, component: str, input_values: numpy.ndarray, output_path: Path) -> str:
        input_path = output_path.with_name("input.f32")
        input_values.astype("<f4").tofile(input_path)
        return subprocess.run(
            [self.executable_path, component, input_path, output_path], check=True, capture_output=True, text=True
        ).stdout

    def embed(self, audio_samples: numpy.ndarray, output_path: Path) -> EmbedderRun:
        printed_scale = self._run("embed", audio_samples, output_path)
        frames = numpy.fromfile(output_path, dtype="<f4").reshape(AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
        return EmbedderRun(frames, float(printed_scale))

    def reformat(self, normalized_audio_frames: numpy.ndarray, output_path: Path) -> numpy.ndarray:
        """float16 [1, SAMPLES_PER_FRAME, 1, AUDIO_FRAME_COUNT]."""
        self._run("reformat", normalized_audio_frames, output_path)
        return numpy.fromfile(output_path, dtype="<f2").reshape(1, SAMPLES_PER_FRAME, 1, AUDIO_FRAME_COUNT)


@pytest.fixture(scope="session")
def accelerate_programs(tmp_path_factory) -> AcceleratePrograms:
    executable_path = tmp_path_factory.mktemp("accelerate") / "accelerate_test"
    compilation = subprocess.run(
        ["xcrun", "swiftc", "-O", "-parse-as-library", *SWIFT_SOURCE_PATHS, "-o", executable_path],
        capture_output=True,
        text=True,
    )
    if compilation.returncode != 0:
        pytest.fail(f"swiftc failed:\n{compilation.stderr}")
    return AcceleratePrograms(executable_path)

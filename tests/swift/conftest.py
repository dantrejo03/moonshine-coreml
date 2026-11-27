"""The app's Swift (swift/Transcription), compiled once per test run into one program the tests call."""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy
import pytest

from moonshine_coreml.coreml_tools.conversion import package_path
from moonshine_coreml.coreml.models import v1, v1_stateful
from moonshine_coreml.reference.hugging_face_model import SAMPLES_PER_FRAME
from moonshine_coreml.data.librispeech import REPOSITORY_ROOT
from moonshine_coreml.versions.baseline import coreml as baseline
from moonshine_coreml.pytorch.models.v1.v1_support import (
    AUDIO_FRAME_COUNT,
    CROSS_ATTENTION_CACHE_SHAPE,
    DECODER_FRAME_COUNT,
)

SWIFT_SOURCE_PATHS = [
    *sorted((REPOSITORY_ROOT / "swift" / "Transcription").glob("*.swift")),
    REPOSITORY_ROOT / "tests" / "swift" / "SwiftTestCommand.swift",
]
# The packages the app bundles.
APP_PACKAGE_PATHS = [
    package_path(baseline.PACKAGES_DIRECTORY, baseline.ENCODER_PACKAGE_NAME, "float16"),
    package_path(baseline.PACKAGES_DIRECTORY, baseline.DECODER_PACKAGE_NAME, "float16"),
    package_path(v1.PACKAGES_DIRECTORY, v1.ENCODER4_CACHED_PACKAGE_NAME, "float16"),
    package_path(v1.PACKAGES_DIRECTORY, v1.DECODER_PACKAGE_NAME, "float16"),
    *(
        package_path(v1.PACKAGES_DIRECTORY, v1_stateful.decoder_package_name("float16", uses_cross_attention_cache), "float16")
        for uses_cross_attention_cache in (False, True)
    ),
]


@dataclass(frozen=True)
class EmbedderRun:
    normalized_audio_frames: numpy.ndarray  # float32 [AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME]
    asinh_input_scale: float


@dataclass(frozen=True)
class DecoderPreparationRun:
    positioned_frames: numpy.ndarray  # float32 [real frame count, 320]
    padded_frames: numpy.ndarray  # float16 [DECODER_FRAME_COUNT, 320]
    cross_attention_mask: numpy.ndarray  # float16 [DECODER_FRAME_COUNT]
    token_ids: list[int]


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

    def prepare_decoder(
        self,
        encoder_frames: numpy.ndarray,
        directory: Path,
        tables_directory: Path = v1_stateful.DECODER_TABLES_DIRECTORY,
    ) -> DecoderPreparationRun:
        names = ("input.f32", "positioned.f32", "padded.f16", "mask.f16")
        input_path, positioned_path, padded_path, mask_path = (directory / name for name in names)
        encoder_frames.astype("<f4").tofile(input_path)
        printed_token_ids = self._run("prepare", tables_directory, input_path, positioned_path, padded_path, mask_path)
        return DecoderPreparationRun(
            numpy.fromfile(positioned_path, dtype="<f4").reshape(-1, 320),
            numpy.fromfile(padded_path, dtype="<f2").reshape(DECODER_FRAME_COUNT, 320),
            numpy.fromfile(mask_path, dtype="<f2"),
            [int(token_id) for token_id in printed_token_ids.split()],
        )

    def fill_cross_attention_cache(
        self, positioned_frames_per_clip: list[numpy.ndarray], directory: Path
    ) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        """One cache, filled for each clip in turn: its keys and values after each, float16
        CROSS_ATTENTION_CACHE_SHAPE."""
        paths_per_clip = []
        for clip_index, positioned_frames in enumerate(positioned_frames_per_clip):
            paths = [directory / f"{clip_index}_{name}" for name in ("frames.f32", "keys.f16", "values.f16")]
            positioned_frames.astype("<f4").tofile(paths[0])
            paths_per_clip.append(paths)
        self._run(
            "cross_attention_cache",
            v1_stateful.DECODER_TABLES_DIRECTORY,
            *(path for paths in paths_per_clip for path in paths),
        )
        return [
            tuple(numpy.fromfile(path, dtype="<f2").reshape(CROSS_ATTENTION_CACHE_SHAPE) for path in paths[1:])
            for paths in paths_per_clip
        ]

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
    tables_directory = v1_stateful.DECODER_TABLES_DIRECTORY
    shutil.copytree(tables_directory, compiled_models_directory / tables_directory.name)
    return SwiftPrograms(executable_path, compiled_models_directory)


def run_or_fail(command: list[str | Path]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        pytest.fail(f"{command[1]} failed:\n{completed.stdout}{completed.stderr}")

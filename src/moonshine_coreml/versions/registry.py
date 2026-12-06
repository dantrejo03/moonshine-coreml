"""Every model version's Core ML side, by the name the scripts take (--version). v1 has variants that share its
packages.

Not in versions/__init__.py, which runs whenever any version is imported: this imports every version's Core ML side,
and the PyTorch tests shouldn't load coremltools.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import coremltools
from transformers import MoonshineStreamingForConditionalGeneration

from moonshine_coreml.versions.baseline import coreml as baseline
from moonshine_coreml.versions.v1 import coreml as v1


@dataclass(frozen=True)
class ModelVersion:
    packages_directory: Path
    # Its packages by package name, for one precision.
    convert_packages: Callable[
        [MoonshineStreamingForConditionalGeneration, coremltools.precision], dict[str, coremltools.models.MLModel]
    ]
    # The saved packages joined, for one precision name: something with transcribe(audio_samples) -> str.
    load_transcriber: Callable[[str], object]
    # The longest audio it takes, if that isn't 35 s.
    max_audio_sample_count: int | None = None


MODEL_VERSIONS: dict[str, ModelVersion] = {
    "baseline": ModelVersion(baseline.PACKAGES_DIRECTORY, baseline.convert_packages, baseline.BaselineTranscriber.load),
    "v1": ModelVersion(v1.PACKAGES_DIRECTORY, v1.convert_packages, v1.TranscriberV1WholeRecording.load),
    # The same packages as v1, with the overlapping-chunk encoder in place of the whole-recording one.
    "v1_overlapping_chunks": ModelVersion(
        v1.PACKAGES_DIRECTORY, v1.convert_packages, v1.TranscriberV1OverlappingChunks.load
    ),
    # Converting either of these writes both stateful decoders; the embedder and encoder are v1's.
    "v1_stateful": ModelVersion(
        v1.PACKAGES_DIRECTORY,
        v1.convert_stateful_packages,
        functools.partial(v1.TranscriberV1Stateful.load, uses_cross_attention_cache=False),
        v1.MAX_AUDIO_SAMPLE_COUNT,
    ),
    "v1_stateful_cross_cache": ModelVersion(
        v1.PACKAGES_DIRECTORY,
        v1.convert_stateful_packages,
        functools.partial(v1.TranscriberV1Stateful.load, uses_cross_attention_cache=True),
        v1.MAX_AUDIO_SAMPLE_COUNT,
    ),
}

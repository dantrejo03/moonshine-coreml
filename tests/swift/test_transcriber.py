"""The app's model versions, compiled for this Mac, with the packages and clips the watch app bundles.

What's checked here is the Swift around the models: V1's chunks and state against Python's, bit for bit, then each
version's token ids against HF's. The packages themselves are checked in tests/coreml.

    .venv/bin/python -m pytest tests/swift
"""

import json
import subprocess

import numpy
import pytest
import torch

from moonshine_coreml.coreml.models.v1 import CoreMLEncoder4Cached
from moonshine_coreml.reference.hugging_face_model import SAMPLE_RATE, load_tokenizer
from moonshine_coreml.data.librispeech import REPOSITORY_ROOT
from moonshine_coreml.versions.baseline.pytorch import ENCODER_FRAME_COUNT
from moonshine_coreml.pytorch.models.v1.v1 import encode_with_cache
from moonshine_coreml.pytorch.models.v1.v1_support import MAX_RECORDING_SAMPLE_COUNT, plan_chunks

WATCH_BENCHMARK_DIRECTORY = REPOSITORY_ROOT / "data" / "watch_benchmark"
ENCODER_CHANNEL_COUNT = 320
STATEFUL_MODEL_VERSIONS = ["v1Stateful", "v1StatefulCrossCache"]  # the cross-attention cache off and on


def load_benchmark_clips() -> list[dict]:
    clip_list_path = WATCH_BENCHMARK_DIRECTORY / "clips.json"
    if not clip_list_path.exists():
        raise FileNotFoundError(f"{clip_list_path} is missing; run scripts/export_watch_benchmark_clips.py first")
    return json.loads(clip_list_path.read_text())["clips"]


BENCHMARK_CLIPS = {clip["utterance_id"]: clip for clip in load_benchmark_clips()}
CLIP_IDS_UP_TO_15_SECONDS = [
    clip_id for clip_id, clip in BENCHMARK_CLIPS.items() if clip["sample_count"] <= MAX_RECORDING_SAMPLE_COUNT
]
CLIP_IDS_BY_MODEL_VERSION = {
    "baseline": list(BENCHMARK_CLIPS),
    "v1Cached": list(BENCHMARK_CLIPS),
    **{model_version: CLIP_IDS_UP_TO_15_SECONDS for model_version in STATEFUL_MODEL_VERSIONS},
}


def clip_audio_path(clip_id: str):
    return WATCH_BENCHMARK_DIRECTORY / BENCHMARK_CLIPS[clip_id]["audio_file_name"]


@pytest.fixture(scope="module")
def v1_encoder_frames_by_clip(swift_programs, tmp_path_factory) -> dict[str, numpy.ndarray]:
    """What Swift hands the decoder for each clip: float32 [ENCODER_FRAME_COUNT, ENCODER_CHANNEL_COUNT]."""
    directory = tmp_path_factory.mktemp("encoder_frames")
    paths = {clip_id: (clip_audio_path(clip_id), directory / f"{clip_id}.f32") for clip_id in BENCHMARK_CLIPS}
    swift_programs.run_with_models("encode", "v1Cached", list(paths.values()))
    return {
        clip_id: numpy.fromfile(output_path, dtype="<f4").reshape(ENCODER_FRAME_COUNT, ENCODER_CHANNEL_COUNT)
        for clip_id, (_, output_path) in paths.items()
    }


@pytest.fixture(scope="module")
def coreml_encoder4_cached() -> CoreMLEncoder4Cached:
    return CoreMLEncoder4Cached.load("float16")


@pytest.fixture(scope="module")
def token_ids_by_model_version(swift_programs, tmp_path_factory) -> dict[str, dict[str, list[int]]]:
    token_ids_by_model_version = {}
    for model_version, clip_ids in CLIP_IDS_BY_MODEL_VERSION.items():
        directory = tmp_path_factory.mktemp("token_ids")
        paths = {clip_id: (clip_audio_path(clip_id), directory / f"{clip_id}.i32") for clip_id in clip_ids}
        # Shortest first, then shortest to longest again: what a longer clip leaves behind must change nothing.
        swift_programs.run_with_models("transcribe", model_version, [*paths.values(), *paths.values()])
        token_ids_by_model_version[model_version] = {
            clip_id: numpy.fromfile(path, dtype="<i4").tolist() for clip_id, (_, path) in paths.items()
        }
    return token_ids_by_model_version


def test_chunk_plan_is_pythons(swift_programs):
    for frame_count, swift_chunks in enumerate(swift_programs.plan(ENCODER_FRAME_COUNT), start=1):
        python_chunks = plan_chunks(frame_count, overlap_frame_count=0)
        assert all(chunk.first_kept_frame == chunk.first_frame for chunk in python_chunks)
        expected_chunks = [
            (chunk.first_frame, chunk.end_of_kept_frames - chunk.first_kept_frame) for chunk in python_chunks
        ]
        assert swift_chunks == expected_chunks, f"{frame_count} frames"
    assert frame_count == ENCODER_FRAME_COUNT


@pytest.mark.parametrize("clip_id", BENCHMARK_CLIPS)
def test_v1_encoder_frames_are_pythons_bit_for_bit(
    swift_programs, v1_encoder_frames_by_clip, coreml_encoder4_cached, clip_id, tmp_path
):
    """The same package in both, so any difference is Swift's chunking, state or copying. Python gets Swift's own
    reformatted frames."""
    audio_samples = numpy.fromfile(clip_audio_path(clip_id), dtype="<f4")
    audio_frames = swift_programs.embed(audio_samples, tmp_path / "frames.f32").normalized_audio_frames
    channels_first_frames = swift_programs.reformat(audio_frames, tmp_path / "reformatted.f16")
    real_frame_count = BENCHMARK_CLIPS[clip_id]["real_encoder_frame_count"]
    python_frames = encode_with_cache(
        coreml_encoder4_cached, torch.from_numpy(channels_first_frames.astype(numpy.float32)), real_frame_count
    )[0, :, 0].T.numpy()

    swift_frames = v1_encoder_frames_by_clip[clip_id]
    assert (swift_frames[real_frame_count:] == 0).all()
    largest_difference = numpy.abs(swift_frames[:real_frame_count] - python_frames).max()
    print(f"\n  {clip_id}: {real_frame_count} frames, max abs {largest_difference:.2e}")
    assert numpy.array_equal(swift_frames[:real_frame_count].view(numpy.uint32), python_frames.view(numpy.uint32))


@pytest.mark.parametrize(
    "model_version, clip_id",
    [(model_version, clip_id) for model_version, clip_ids in CLIP_IDS_BY_MODEL_VERSION.items() for clip_id in clip_ids],
)
def test_token_ids_are_hugging_faces(token_ids_by_model_version, model_version, clip_id):
    tokenizer = load_tokenizer()
    token_ids = token_ids_by_model_version[model_version][clip_id]
    hugging_face_token_ids = BENCHMARK_CLIPS[clip_id]["hugging_face_token_ids"]
    assert token_ids == hugging_face_token_ids, (
        f"\n  Swift: {tokenizer.decode(token_ids, skip_special_tokens=True)}"
        f"\n  HF:    {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )


@pytest.mark.parametrize("model_version", STATEFUL_MODEL_VERSIONS)
@pytest.mark.parametrize("extra_sample_count", [1, SAMPLE_RATE], ids=["1 sample over", "1 s over"])
def test_audio_past_15_seconds_throws(swift_programs, tmp_path, model_version, extra_sample_count):
    sample_count = MAX_RECORDING_SAMPLE_COUNT + extra_sample_count
    numpy.zeros(sample_count, dtype="<f4").tofile(tmp_path / "audio.f32")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        swift_programs.run_with_models(
            "transcribe", model_version, [(tmp_path / "audio.f32", tmp_path / "token_ids.i32")]
        )
    assert f"audio has {sample_count} samples" in raised.value.stderr
    assert "240000 (15 s)" in raised.value.stderr

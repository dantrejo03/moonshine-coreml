"""The app's two model versions, compiled for this Mac, with the packages and clips the watch app bundles.

What's checked here is the Swift around the models: V1's chunks and state against Python's, bit for bit, then each
version's token ids against HF's. The packages themselves are checked in tests/coreml.

    .venv/bin/python -m pytest tests/swift
"""

import json

import numpy
import pytest
import torch

from moonshine_coreml.coreml.models.v1 import CoreMLEncoder4Cached
from moonshine_coreml.hugging_face_model import load_tokenizer
from moonshine_coreml.librispeech import REPOSITORY_ROOT
from moonshine_coreml.pytorch.models.baseline import ENCODER_FRAME_COUNT
from moonshine_coreml.pytorch.models.v1 import encode_with_cache, plan_chunks

WATCH_BENCHMARK_DIRECTORY = REPOSITORY_ROOT / "data" / "watch_benchmark"
ENCODER_CHANNEL_COUNT = 320
MODEL_VERSIONS = ["baseline", "v1Cached"]


def load_benchmark_clips() -> list[dict]:
    clip_list_path = WATCH_BENCHMARK_DIRECTORY / "clips.json"
    if not clip_list_path.exists():
        raise FileNotFoundError(f"{clip_list_path} is missing; run scripts/export_watch_benchmark_clips.py first")
    return json.loads(clip_list_path.read_text())["clips"]


BENCHMARK_CLIPS = {clip["utterance_id"]: clip for clip in load_benchmark_clips()}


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


@pytest.fixture(scope="module", params=MODEL_VERSIONS)
def token_ids_by_clip(request, swift_programs, tmp_path_factory) -> dict[str, list[int]]:
    directory = tmp_path_factory.mktemp("token_ids")
    paths = {clip_id: (clip_audio_path(clip_id), directory / f"{clip_id}.i32") for clip_id in BENCHMARK_CLIPS}
    swift_programs.run_with_models("transcribe", request.param, list(paths.values()))
    return {clip_id: numpy.fromfile(path, dtype="<i4").tolist() for clip_id, (_, path) in paths.items()}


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


@pytest.mark.parametrize("clip_id", BENCHMARK_CLIPS)
def test_token_ids_are_hugging_faces(token_ids_by_clip, clip_id):
    tokenizer = load_tokenizer()
    hugging_face_token_ids = BENCHMARK_CLIPS[clip_id]["hugging_face_token_ids"]
    assert token_ids_by_clip[clip_id] == hugging_face_token_ids, (
        f"\n  Swift: {tokenizer.decode(token_ids_by_clip[clip_id], skip_special_tokens=True)}"
        f"\n  HF:    {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )

"""Loads the converted baseline packages and runs them on numpy arrays.

    from moonshine_coreml.coreml.prediction import load_encoder, predict_encoder_frames
    encoder_model = load_encoder("float16")
    encoder_frames = predict_encoder_frames(encoder_model, audio_input, encoder_frame_mask)

Which processors run a model is chosen here, at load time, not at conversion:
  float32  CPU only: the test instrument. The CPU computes float32 exactly as asked, so this checks the conversion.
  float16  CPU and Neural Engine: what the watch app will load. Core ML still decides per operation whether the
           Neural Engine or the CPU runs it, so this measures accuracy on whatever this Mac picks.
"""

from pathlib import Path

import coremltools
import numpy

from moonshine_coreml.coreml.conversion import decoder_package_path, encoder_package_path

COMPUTE_UNITS_BY_PRECISION = {
    "float32": coremltools.ComputeUnit.CPU_ONLY,
    "float16": coremltools.ComputeUnit.CPU_AND_NE,
}


def load_package(package_path: Path, precision_name: str) -> coremltools.models.MLModel:
    if not package_path.exists():
        raise FileNotFoundError(f"{package_path} is missing; run scripts/convert_baseline.py first")
    return coremltools.models.MLModel(str(package_path), compute_units=COMPUTE_UNITS_BY_PRECISION[precision_name])


def load_encoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(encoder_package_path(precision_name), precision_name)


def load_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(decoder_package_path(precision_name), precision_name)


# Input and output names are the ones convert_encoder and convert_decoder declare.


def predict_encoder_frames(
    encoder_model: coremltools.models.MLModel, audio_input: numpy.ndarray, encoder_frame_mask: numpy.ndarray
) -> numpy.ndarray:
    """audio_input float32 [1, FIXED_AUDIO_SAMPLE_COUNT] and encoder_frame_mask int32 [1, ENCODER_FRAME_COUNT], from
    prepare_encoder_inputs. Returns encoder_frames float32 [1, ENCODER_FRAME_COUNT, 320]."""
    return encoder_model.predict({
        "audio_samples": audio_input.astype(numpy.float32),
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["encoder_frames"]


def predict_logits(
    decoder_model: coremltools.models.MLModel,
    token_ids: numpy.ndarray,
    encoder_frames: numpy.ndarray,
    encoder_frame_mask: numpy.ndarray,
) -> numpy.ndarray:
    """token_ids int32 [1, token_count], every token so far starting with the start token. Returns logits float32
    [1, vocabulary_size], the scores for the next token."""
    return decoder_model.predict({
        "token_ids": token_ids.astype(numpy.int32),
        "encoder_frames": encoder_frames.astype(numpy.float32),
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["logits"]

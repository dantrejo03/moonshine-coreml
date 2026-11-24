"""Loads the converted packages and runs them on numpy arrays.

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

from moonshine_coreml.coreml.conversion import (
    BASELINE_MODELS_DIRECTORY,
    CROSS_ATTENTION_CACHE_MODELS_DIRECTORY,
    PADDED_CROSS_ATTENTION_MODELS_DIRECTORY,
    SELF_ATTENTION_CACHE_MODELS_DIRECTORY,
    package_path,
)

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


def load_encoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(BASELINE_MODELS_DIRECTORY, "encoder", precision_name, "convert_baseline.py")


def load_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(BASELINE_MODELS_DIRECTORY, "decoder", precision_name, "convert_baseline.py")


def load_cross_attention_cache_builder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(
        CROSS_ATTENTION_CACHE_MODELS_DIRECTORY,
        "cross_attention_cache_builder",
        precision_name,
        "convert_cross_attention_cache.py",
    )


def load_cross_attention_cached_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(
        CROSS_ATTENTION_CACHE_MODELS_DIRECTORY,
        "cross_attention_cached_decoder",
        precision_name,
        "convert_cross_attention_cache.py",
    )


def load_self_attention_cached_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(
        SELF_ATTENTION_CACHE_MODELS_DIRECTORY,
        "self_attention_cached_decoder",
        precision_name,
        "convert_self_attention_cache.py",
    )


def load_padded_cross_attention_cache_builder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(
        PADDED_CROSS_ATTENTION_MODELS_DIRECTORY,
        "padded_cross_attention_cache_builder",
        precision_name,
        "convert_padded_cross_attention.py",
    )


def load_padded_cross_attention_decoder(precision_name: str) -> coremltools.models.MLModel:
    return load_package(
        PADDED_CROSS_ATTENTION_MODELS_DIRECTORY,
        "padded_cross_attention_decoder",
        precision_name,
        "convert_padded_cross_attention.py",
    )


def input_shape(model: coremltools.models.MLModel, input_name: str) -> tuple[int, ...]:
    """A fixed-shape input's shape, as the package declares it."""
    for model_input in model.get_spec().description.input:
        if model_input.name == input_name:
            return tuple(model_input.type.multiArrayType.shape)
    raise ValueError(f"the model has no input named {input_name}")


# Input and output names are the ones the convert_ functions in conversion.py declare.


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


def predict_cross_attention_cache(
    cross_attention_cache_builder_model: coremltools.models.MLModel, encoder_frames: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """encoder_frames float32 [1, ENCODER_FRAME_COUNT, 320]. Returns cross_attention_keys and cross_attention_values,
    each [layer_count, head_count, ENCODER_FRAME_COUNT, head_dim] in the package's precision."""
    outputs = cross_attention_cache_builder_model.predict({"encoder_frames": encoder_frames.astype(numpy.float32)})
    return outputs["cross_attention_keys"], outputs["cross_attention_values"]


def predict_logits_from_cross_attention_cache(
    cross_attention_cached_decoder_model: coremltools.models.MLModel,
    token_ids: numpy.ndarray,
    cross_attention_keys: numpy.ndarray,
    cross_attention_values: numpy.ndarray,
    encoder_frame_mask: numpy.ndarray,
) -> numpy.ndarray:
    """token_ids int32 [1, token_count], every token so far starting with the start token. The keys and values may be
    float16 or float32: coremltools hands float16 arrays to Core ML as float32, and Core ML converts to the package's
    input type. Returns logits float32 [1, vocabulary_size], the scores for the next token."""
    return cross_attention_cached_decoder_model.predict({
        "token_ids": token_ids.astype(numpy.int32),
        "cross_attention_keys": cross_attention_keys,
        "cross_attention_values": cross_attention_values,
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })["logits"]


def predict_one_token_step(
    self_attention_cached_decoder_model: coremltools.models.MLModel,
    token_id: numpy.ndarray,
    position_one_hot: numpy.ndarray,
    self_attention_keys: numpy.ndarray,
    self_attention_values: numpy.ndarray,
    self_attention_cache_mask: numpy.ndarray,
    cross_attention_keys: numpy.ndarray,
    cross_attention_values: numpy.ndarray,
    encoder_frame_mask: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """One step of the self-attention cached decoder; shapes as in SelfAttentionCachedDecoder.forward. Float arrays may
    be float16 or float32, as in predict_logits_from_cross_attention_cache. Returns logits float32 [1, vocabulary_size]
    and the token's keys and values [layer_count, head_count, 1, head_dim] in the package's precision."""
    outputs = self_attention_cached_decoder_model.predict({
        "token_id": token_id.astype(numpy.int32),
        "position_one_hot": position_one_hot,
        "self_attention_keys": self_attention_keys,
        "self_attention_values": self_attention_values,
        "self_attention_cache_mask": self_attention_cache_mask.astype(numpy.int32),
        "cross_attention_keys": cross_attention_keys,
        "cross_attention_values": cross_attention_values,
        "encoder_frame_mask": encoder_frame_mask.astype(numpy.int32),
    })
    return outputs["logits"], outputs["new_self_attention_keys"], outputs["new_self_attention_values"]

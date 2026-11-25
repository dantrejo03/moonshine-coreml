"""v1_stateful with the cross-attention cache on. Converting either version writes both decoders."""

import functools

from moonshine_coreml.coreml.models.v1_stateful import (
    MAX_AUDIO_SAMPLE_COUNT,
    PACKAGES_DIRECTORY,
    TranscriberV1Stateful,
    convert_packages,
)

__all__ = ["MAX_AUDIO_SAMPLE_COUNT", "PACKAGES_DIRECTORY", "convert_packages", "load_transcriber"]

load_transcriber = functools.partial(TranscriberV1Stateful.load, uses_cross_attention_cache=True)

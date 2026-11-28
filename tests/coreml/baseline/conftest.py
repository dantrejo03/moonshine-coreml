"""The baseline's Core ML packages, each loaded once per test run.

Every precision is loaded into one dict, and tests choose a precision with @pytest.mark.parametrize. A parametrized
session fixture would instead be torn down and reloaded whenever pytest switched precision while it also switched test
signal, and every load of the float16 package compiles it for the Neural Engine again.
"""

import coremltools
import pytest

from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.versions.baseline.coreml import load_decoder, load_encoder


@pytest.fixture(scope="session")
def coreml_encoders_by_precision() -> dict[str, coremltools.models.MLModel]:
    return {precision_name: load_encoder(precision_name) for precision_name in COMPUTE_UNITS_BY_PRECISION}


@pytest.fixture(scope="session")
def coreml_decoders_by_precision() -> dict[str, coremltools.models.MLModel]:
    return {precision_name: load_decoder(precision_name) for precision_name in COMPUTE_UNITS_BY_PRECISION}

"""Temporary: V1's decoder is in v1/v1.py and v1/v1_support.py. Passes their names through, until the code outside
imports them from those files."""

from moonshine_coreml.pytorch.models.v1.v1 import *  # noqa: F403
from moonshine_coreml.pytorch.models.v1.v1_support import *  # noqa: F403

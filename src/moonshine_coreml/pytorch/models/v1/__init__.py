"""Temporary: passes the names of v1.py and v1_support.py through, until the code outside this folder imports them from
those files."""

from moonshine_coreml.pytorch.models.v1.v1 import *  # noqa: F403
from moonshine_coreml.pytorch.models.v1.v1_support import *  # noqa: F403

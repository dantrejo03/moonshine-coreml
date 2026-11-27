"""Measures for comparing one model's outputs with a reference's."""

import numpy


def cosine_per_row(actual: numpy.ndarray, expected: numpy.ndarray) -> numpy.ndarray:
    """Cosine similarity of each row (the last axis) of two arrays, computed in float64. 1 means the same direction.

    A row is one encoder frame or one decoder step's logits. Pass flattened arrays for one number over everything.
    """
    actual, expected = actual.astype(numpy.float64), expected.astype(numpy.float64)
    return (actual * expected).sum(axis=-1) / (numpy.linalg.norm(actual, axis=-1) * numpy.linalg.norm(expected, axis=-1))

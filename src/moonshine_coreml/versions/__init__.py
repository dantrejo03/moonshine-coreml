"""One folder per model version, each with its PyTorch modules (pytorch.py) and its Core ML packages (coreml.py).

baseline is the naive model; v1 splits it differently. A version imports shared code, never another version: what V1
took from the baseline is copied into it. registry.py lists them for the scripts.
"""

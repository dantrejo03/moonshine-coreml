"""Exports the numbers the app's Swift needs for V1's own decoder.

    .venv/bin/python scripts/models/export_decoder_tables.py

Writes models/v1/v1_decoder_tables/, which the app bundles as it is. Each file is raw little-endian float32:
  audio_positions.f32              [750, 320]  what is added to each encoder frame (DecoderPreparation.swift)
  rotary_cos.f32, rotary_sin.f32   [96, 40]    a row for each token position (StatefulDecoder.swift)
  cross_attention_projections.f32  [6, 2, 320, 320]  each layer's key then value weights (CrossAttentionCache.swift),
                                   transposed, so that frames [m, 320] times one of them is the projection
"""

import numpy
import torch

from moonshine_coreml.coreml.models.v1_stateful import DECODER_TABLES_DIRECTORY
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.pytorch.models.v1.v1_support import DECODER_FRAME_COUNT, make_rotary_tables


def main() -> None:
    model, _ = load_model_and_tokenizer()
    decoder = model.model.decoder
    projections = torch.stack([
        torch.stack([layer.encoder_attn.k_proj.weight.T, layer.encoder_attn.v_proj.weight.T]) for layer in decoder.layers
    ])
    rotary_cos, rotary_sin = make_rotary_tables(model)
    tables = {
        "audio_positions": decoder.pos_emb.weight[:DECODER_FRAME_COUNT],
        "rotary_cos": rotary_cos,
        "rotary_sin": rotary_sin,
        "cross_attention_projections": projections,
    }
    DECODER_TABLES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = DECODER_TABLES_DIRECTORY / f"{name}.f32"
        numpy.ascontiguousarray(table.detach().numpy()).astype("<f4").tofile(path)
        print(f"{path.name}: {list(table.shape)}, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

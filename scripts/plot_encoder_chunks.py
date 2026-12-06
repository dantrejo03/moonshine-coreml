"""Draw the writeup's chunked encoder diagram: which encoder frames each call computes, which it keeps, and what it
hands to the next call. The sizes come from versions/v1/pytorch_support.py, so the drawing matches the code.

Writes results/encoder_chunks.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from moonshine_coreml.versions.v1.pytorch_support import (
    ENCODER_CHUNK_FRAME_COUNT,
    LOOKAHEAD_FRAME_COUNT,
    NEW_FRAME_COUNT,
    PAST_FRAMES_PER_LAYER,
)

repository_root = Path(__file__).resolve().parent.parent
output_path = repository_root / "results" / "encoder_chunks.png"

SECONDS_PER_ENCODER_FRAME = 0.02
DRAWN_CHUNK_COUNT = 3

# The same palette as plot_latency_by_recording_length.py.
surface_color = "#fcfcfb"
text_primary_color = "#1a1a19"
text_secondary_color = "#5f5e58"
grid_color = "#e4e3dd"
kept_color = "#eb6834"
recomputed_color = "#f6c3ad"
cache_color = "#2a78d6"

figure, axes = plt.subplots(figsize=(8, 3.6), dpi=200)
figure.patch.set_facecolor(surface_color)
axes.set_facecolor(surface_color)

bar_height = 0.5
for chunk_index in range(DRAWN_CHUNK_COUNT):
    row = DRAWN_CHUNK_COUNT - 1 - chunk_index
    first_frame = chunk_index * NEW_FRAME_COUNT
    axes.broken_barh([(first_frame, NEW_FRAME_COUNT)], (row - bar_height / 2, bar_height), color=kept_color)
    axes.broken_barh(
        [(first_frame + NEW_FRAME_COUNT, LOOKAHEAD_FRAME_COUNT)], (row - bar_height / 2, bar_height),
        color=recomputed_color,
    )
    if chunk_index > 0:
        axes.broken_barh(
            [(first_frame - PAST_FRAMES_PER_LAYER, PAST_FRAMES_PER_LAYER)], (row - bar_height / 2, bar_height),
            color=cache_color,
        )
    axes.text(first_frame + NEW_FRAME_COUNT / 2, row, f"call {chunk_index + 1}: keeps frames {first_frame} to "
              f"{first_frame + NEW_FRAME_COUNT - 1}", ha="center", va="center", color="white", fontsize=9)

last_frame = DRAWN_CHUNK_COUNT * NEW_FRAME_COUNT + LOOKAHEAD_FRAME_COUNT
frame_ticks = [chunk_index * NEW_FRAME_COUNT for chunk_index in range(DRAWN_CHUNK_COUNT + 1)]
axes.set_xticks(frame_ticks, [f"{frame}\n{frame * SECONDS_PER_ENCODER_FRAME:.1f} s" for frame in frame_ticks])
axes.set_xlim(-10, last_frame + 10)
axes.set_ylim(-0.6, DRAWN_CHUNK_COUNT - 0.4)
axes.set_yticks([])
axes.set_xlabel("Encoder frame (20 ms of audio each)", color=text_secondary_color)
axes.set_title(f"The encoder runs {ENCODER_CHUNK_FRAME_COUNT} frames per call, about "
               f"{ENCODER_CHUNK_FRAME_COUNT * SECONDS_PER_ENCODER_FRAME:.0f} s of audio", loc="left",
               color=text_primary_color, fontsize=12)
axes.grid(axis="x", color=grid_color, linewidth=0.8)
axes.set_axisbelow(True)
for spine_name in ("top", "right", "left"):
    axes.spines[spine_name].set_visible(False)
axes.spines["bottom"].set_color(grid_color)
axes.tick_params(colors=text_secondary_color, length=0)
axes.legend(
    handles=[
        Patch(color=kept_color, label="kept: final after this call"),
        Patch(color=recomputed_color, label=f"last {LOOKAHEAD_FRAME_COUNT} frames: not final yet, computed again by "
                                            "the next call"),
        Patch(color=cache_color, label=f"cache: each attention layer's keys and values for the {PAST_FRAMES_PER_LAYER} "
                                       "frames before the call"),
    ],
    loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, labelcolor=text_primary_color, fontsize=9,
)

figure.tight_layout()
figure.savefig(output_path, facecolor=surface_color, bbox_inches="tight")
print(f"wrote {output_path}")

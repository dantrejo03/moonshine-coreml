"""Draw the README's headline chart: release to text by clip length, baseline against V1, on the watch.

The numbers are the medians from the watch logs, as in the README's tables:
results/baseline/watch.log and results/v1/watch_stateful.log (V1 with the cross-attention cache off).
Writes results/release_to_text_by_clip_length.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt

repository_root = Path(__file__).resolve().parent.parent
output_path = repository_root / "results" / "release_to_text_by_clip_length.png"

baseline_clip_seconds = [1.3, 3.7, 5.8, 9.6]
baseline_release_to_text_milliseconds = [805, 1072, 1326, 1554]
v1_clip_seconds = [1.3, 3.7, 5.8, 9.6, 15.0]
v1_release_to_text_milliseconds = [72, 175, 279, 354, 919]

surface_color = "#fcfcfb"
text_primary_color = "#1a1a19"
text_secondary_color = "#5f5e58"
grid_color = "#e4e3dd"
baseline_color = "#2a78d6"
v1_color = "#eb6834"

figure, axes = plt.subplots(figsize=(8, 4.5), dpi=200)
figure.patch.set_facecolor(surface_color)
axes.set_facecolor(surface_color)

axes.plot(baseline_clip_seconds, baseline_release_to_text_milliseconds, color=baseline_color, linewidth=2,
          marker="o", markersize=7, markeredgecolor=surface_color, markeredgewidth=2, label="Baseline")
axes.plot(v1_clip_seconds, v1_release_to_text_milliseconds, color=v1_color, linewidth=2,
          marker="s", markersize=7, markeredgecolor=surface_color, markeredgewidth=2, label="V1")

axes.annotate("Baseline  1,554 ms", (baseline_clip_seconds[-1], baseline_release_to_text_milliseconds[-1]),
              xytext=(10, 0), textcoords="offset points", va="center", color=text_primary_color, fontsize=10)
axes.annotate("V1  919 ms", (v1_clip_seconds[-1], v1_release_to_text_milliseconds[-1]),
              xytext=(-10, 12), textcoords="offset points", ha="right", color=text_primary_color, fontsize=10)
axes.annotate("V1  354 ms", (v1_clip_seconds[3], v1_release_to_text_milliseconds[3]),
              xytext=(0, -18), textcoords="offset points", ha="center", color=text_secondary_color, fontsize=9)

axes.set_xlim(0, 16)
axes.set_ylim(0, 1800)
axes.set_xlabel("Clip length (s)", color=text_secondary_color)
axes.set_ylabel("Release to text (ms)", color=text_secondary_color)
axes.set_title("Release to text on Apple Watch Series 9, median of 5 runs", loc="left",
               color=text_primary_color, fontsize=12)
axes.grid(axis="y", color=grid_color, linewidth=0.8)
axes.set_axisbelow(True)
for spine_name in ("top", "right", "left"):
    axes.spines[spine_name].set_visible(False)
axes.spines["bottom"].set_color(grid_color)
axes.tick_params(colors=text_secondary_color, length=0)
axes.legend(loc="upper left", frameon=False, labelcolor=text_primary_color)

figure.tight_layout()
figure.savefig(output_path, facecolor=surface_color)
print(f"wrote {output_path}")

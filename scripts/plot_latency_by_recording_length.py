"""Draw the README's headline chart: latency (release to text, in the logs) by recording length, baseline against the
optimized pipeline, on the watch.

The numbers are the medians from the watch logs, as in the README's tables: results/watch/baseline.log and
results/watch/optimized.log (the optimized pipeline, V1 stateful in the code, with the cross-attention cache off).
Writes results/latency_by_recording_length.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

repository_root = Path(__file__).resolve().parent.parent
output_path = repository_root / "results" / "latency_by_recording_length.png"

baseline_recording_seconds = [1.3, 3.7, 5.8, 9.6]
baseline_latency_milliseconds = [805, 1072, 1326, 1554]
optimized_recording_seconds = [1.3, 3.7, 5.8, 9.6, 15.0]
optimized_latency_milliseconds = [72, 175, 279, 354, 919]

surface_color = "#fcfcfb"
text_primary_color = "#1a1a19"
text_secondary_color = "#5f5e58"
grid_color = "#e4e3dd"
baseline_color = "#2a78d6"
optimized_color = "#eb6834"

figure, axes = plt.subplots(figsize=(8, 4.5), dpi=200)
figure.patch.set_facecolor(surface_color)
axes.set_facecolor(surface_color)

axes.plot(baseline_recording_seconds, baseline_latency_milliseconds, color=baseline_color, linewidth=2,
          marker="o", markersize=7, markeredgecolor=surface_color, markeredgewidth=2, label="Baseline")
axes.plot(optimized_recording_seconds, optimized_latency_milliseconds, color=optimized_color, linewidth=2,
          marker="s", markersize=7, markeredgecolor=surface_color, markeredgewidth=2, label="Optimized")

axes.annotate("Baseline  1,554 ms", (baseline_recording_seconds[-1], baseline_latency_milliseconds[-1]),
              xytext=(10, 0), textcoords="offset points", va="center", color=text_primary_color, fontsize=10)
axes.annotate("Optimized  919 ms", (optimized_recording_seconds[-1], optimized_latency_milliseconds[-1]),
              xytext=(-10, 12), textcoords="offset points", ha="right", color=text_primary_color, fontsize=10)
axes.annotate("Optimized  354 ms", (optimized_recording_seconds[3], optimized_latency_milliseconds[3]),
              xytext=(-10, 12), textcoords="offset points", ha="right", color=text_primary_color, fontsize=10)

axes.set_xlim(0, 16)
axes.set_ylim(0, 1800)
axes.set_xlabel("Recording length (s)", color=text_secondary_color)
axes.set_ylabel("Latency after the recording ends (ms)", color=text_secondary_color)
axes.set_title("Latency on Apple Watch Series 9, median of 5 runs", loc="left",
               color=text_primary_color, fontsize=12)
axes.grid(axis="y", color=grid_color, linewidth=0.8)
axes.set_axisbelow(True)
for spine_name in ("top", "right", "left"):
    axes.spines[spine_name].set_visible(False)
axes.spines["bottom"].set_color(grid_color)
axes.tick_params(colors=text_secondary_color, length=0)
# Legend keys drawn without the markers' surface-colored edges, which would otherwise cut the key's line in two.
legend_keys = [
    Line2D([], [], color=baseline_color, linewidth=2, marker="o", markersize=7, label="Baseline"),
    Line2D([], [], color=optimized_color, linewidth=2, marker="s", markersize=7, label="Optimized"),
]
axes.legend(handles=legend_keys, loc="upper left", frameon=False, labelcolor=text_primary_color)

figure.tight_layout()
figure.savefig(output_path, facecolor=surface_color)
print(f"wrote {output_path}")

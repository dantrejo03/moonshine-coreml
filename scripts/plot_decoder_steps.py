"""Draw the writeup's decoder chart: time per decoder step by its position in the transcript, baseline against the
optimized pipeline, on the watch.

The numbers are the per-step medians of the decoder's prediction, from the "decoder steps, prediction" lines of two
watch logs: the baseline on the 35 s recording in results/watch/baseline.log, and the optimized pipeline (V1 stateful,
cross-attention cache off) on the 15 s recording in results/watch/optimized.log. Choosing the token adds 0.1 to
0.3 ms per step and isn't drawn. Writes results/decoder_step_by_position.png.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt

repository_root = Path(__file__).resolve().parent.parent
watch_logs_directory = repository_root / "results" / "watch"
output_path = repository_root / "results" / "decoder_step_by_position.png"

# The longest recording each pipeline takes, so each line runs as far as its decoder goes.
BASELINE_35_SECOND_CLIP_ID = "4507-16021-0047"
OPTIMIZED_15_SECOND_CLIP_ID = "7176-88083-0013"


def read_step_prediction_medians(log_path: Path, clip_id: str) -> list[float]:
    """The clip's median prediction time per step, in step order, from lines like
    'benchmark | decoder steps, prediction <clip id>, median ms, steps 41-80: 45.3 46.0 ...'."""
    line_pattern = re.compile(rf"decoder steps, prediction {re.escape(clip_id)}, median ms, steps (\d+)-(\d+): (.+)$")
    step_medians: list[float] = []
    for line in log_path.read_text().splitlines():
        match = line_pattern.search(line)
        if match is None:
            continue
        first_step, last_step = int(match[1]), int(match[2])
        values = [float(value) for value in match[3].split()]
        if first_step != len(step_medians) + 1 or len(values) != last_step - first_step + 1:
            raise ValueError(
                f"{log_path.name}: the line for steps {first_step}-{last_step} is out of order or miscounted"
            )
        step_medians.extend(values)
    if not step_medians:
        raise ValueError(f"{log_path.name} has no decoder step lines for {clip_id}")
    return step_medians


baseline_step_milliseconds = read_step_prediction_medians(
    watch_logs_directory / "baseline.log", BASELINE_35_SECOND_CLIP_ID
)
optimized_step_milliseconds = read_step_prediction_medians(
    watch_logs_directory / "optimized.log", OPTIMIZED_15_SECOND_CLIP_ID
)
baseline_step_numbers = range(1, len(baseline_step_milliseconds) + 1)
optimized_step_numbers = range(1, len(optimized_step_milliseconds) + 1)

# The same palette as plot_latency_by_recording_length.py.
surface_color = "#fcfcfb"
text_primary_color = "#1a1a19"
text_secondary_color = "#5f5e58"
grid_color = "#e4e3dd"
baseline_color = "#2a78d6"
optimized_color = "#eb6834"

figure, axes = plt.subplots(figsize=(8, 4.5), dpi=200)
figure.patch.set_facecolor(surface_color)
axes.set_facecolor(surface_color)

axes.plot(baseline_step_numbers, baseline_step_milliseconds, color=baseline_color, linewidth=2,
          label="Baseline, 35 s recording")
axes.plot(optimized_step_numbers, optimized_step_milliseconds, color=optimized_color, linewidth=2,
          label="Optimized, 15 s recording")

# The last step, the one the README and the writeup quote.
axes.annotate(f"{baseline_step_milliseconds[-1]:.0f} ms at step {len(baseline_step_milliseconds)}",
              (len(baseline_step_milliseconds), baseline_step_milliseconds[-1]),
              xytext=(0, 12), textcoords="offset points", ha="right", va="bottom", color=text_primary_color,
              fontsize=10)
axes.annotate("about 12 ms per step", (len(optimized_step_milliseconds), optimized_step_milliseconds[-1]),
              xytext=(8, 0), textcoords="offset points", va="center", color=text_primary_color, fontsize=10)

axes.set_xlim(0, 175)
axes.set_ylim(0, 140)
axes.set_xlabel("Decoder step (tokens written so far)", color=text_secondary_color)
axes.set_ylabel("Time per step (ms)", color=text_secondary_color)
axes.set_title("Time per decoder step on Apple Watch Series 9, median of 5 runs", loc="left",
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

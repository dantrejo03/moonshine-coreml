"""Sweeps the encoder attention window and graphs WER for each one, to see how accuracy depends on window size.

Two separate knobs, because they cost different things on the watch:
  frames before (past context)   - more costs compute
  frames after  (future context) - more costs latency: the watch must wait for that much future audio
"frames after" applies to the 4 lookahead layers; the 2 middle layers stay past-only. The grid includes
fully causal (after = 0) and full attention (all / all). The model was trained near 16 before / 4 after.

Run from the top of the repo: .venv/bin/python research/sweep_encoder_windows.py
Uses every 5th utterance by default (524 of 2620, about 50 minutes for the 30 windows); --utterance-step 1 for all.
Finished windows are kept in results/encoder_window/sweep_summary.json, so an interrupted run picks up where it left
off. --plot-only redraws results/encoder_window/sweep.png from that summary without running the model. The printout is
results/encoder_window/sweep.log.
"""

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from moonshine_coreml.reference.encoder_window import REFERENCE_ENCODER_WINDOW, EncoderWindow
from moonshine_coreml import REPOSITORY_ROOT
from moonshine_coreml.evaluation.evaluation import ENCODER_WINDOW_RESULTS_DIRECTORY, evaluate_encoder_window
from moonshine_coreml.reference.hugging_face_model import load_model_and_tokenizer
from moonshine_coreml.evaluation.librispeech import load_librispeech_test_clean_utterances

FRAMES_BEFORE_VALUES = [4, 8, 16, 32, None]  # None = unlimited
FRAMES_AFTER_VALUES = [0, 1, 2, 4, 8, None]
PAPER_TRAINED_WINDOW = REFERENCE_ENCODER_WINDOW  # outlined on the graph
MILLISECONDS_PER_ENCODER_FRAME = 20

SUMMARY_PATH = ENCODER_WINDOW_RESULTS_DIRECTORY / "sweep_summary.json"
GRAPH_PATH = ENCODER_WINDOW_RESULTS_DIRECTORY / "sweep.png"
TRANSCRIPTS_DIRECTORY = ENCODER_WINDOW_RESULTS_DIRECTORY / "sweep"

# Sequential blue ramp, light (few errors) to dark (many errors).
SEQUENTIAL_BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TEXT_COLOR_ON_LIGHT_CELL = "#1f1f1d"
TEXT_COLOR_ON_DARK_CELL = "#ffffff"
OUTLINE_COLOR = "#1f1f1d"


def load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text()) if SUMMARY_PATH.is_file() else {}


def summary_key(window: EncoderWindow, utterance_step: int) -> str:
    return f"{window.label}_every{utterance_step}"


def run_sweep(utterance_step: int) -> None:
    utterances = load_librispeech_test_clean_utterances()[::utterance_step]
    summary = load_summary()
    model, tokenizer = load_model_and_tokenizer()
    windows = [EncoderWindow(before, after) for before in FRAMES_BEFORE_VALUES for after in FRAMES_AFTER_VALUES]
    for window_number, window in enumerate(windows, start=1):
        key = summary_key(window, utterance_step)
        if key in summary:
            continue
        print(f"[{window_number}/{len(windows)}] {window.label} on {len(utterances)} utterances", flush=True)
        result = evaluate_encoder_window(
            model, tokenizer, utterances, window, TRANSCRIPTS_DIRECTORY / f"{key}.jsonl"
        )
        summary[key] = {
            "frames_before": window.frames_before,
            "frames_after": window.frames_after,
            "utterance_step": utterance_step,
            "utterance_count": result.utterance_count,
            "word_error_count": result.word_error_count,
            "reference_word_count": result.reference_word_count,
            "word_error_rate_percent": result.word_error_rate_percent,
        }
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))  # after every window, so progress survives a stop
        print(f"  WER {result.word_error_rate_percent:.2f}%", flush=True)


def frames_axis_label(frames: int | None) -> str:
    return "all" if frames is None else f"{frames}\n({frames * MILLISECONDS_PER_ENCODER_FRAME} ms)"


def plot_sweep(utterance_step: int) -> None:
    summary = load_summary()
    word_error_rates = [
        [summary.get(summary_key(EncoderWindow(before, after), utterance_step), {}).get("word_error_rate_percent")
         for before in FRAMES_BEFORE_VALUES]
        for after in FRAMES_AFTER_VALUES
    ]
    measured = [rate for row in word_error_rates for rate in row if rate is not None]
    if not measured:
        raise ValueError(f"No results for --utterance-step {utterance_step} in {SUMMARY_PATH}; run the sweep first")
    utterance_count = next(entry["utterance_count"] for entry in summary.values()
                           if entry["utterance_step"] == utterance_step)

    figure, axes = pyplot.subplots(figsize=(8.5, 6.5), dpi=150)
    colormap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE_RAMP)
    # Log scale: broken windows reach 100%+ WER and would otherwise flatten the 2-20% cells into one shade.
    lowest_log_rate, highest_log_rate = math.log(max(min(measured), 0.1)), math.log(max(measured))
    for row_index, row in enumerate(word_error_rates):
        for column_index, rate in enumerate(row):
            if rate is None:
                continue
            log_rate_span = highest_log_rate - lowest_log_rate
            position = (math.log(max(rate, 0.1)) - lowest_log_rate) / log_rate_span if log_rate_span > 0 else 0
            # 2px-style surface gap between cells: draw each cell slightly inset on a white background.
            axes.add_patch(Rectangle((column_index - 0.48, row_index - 0.48), 0.96, 0.96,
                                     facecolor=colormap(position), edgecolor="none"))
            axes.text(column_index, row_index, f"{rate:.2f}%", ha="center", va="center", fontsize=10,
                      color=TEXT_COLOR_ON_DARK_CELL if position > 0.45 else TEXT_COLOR_ON_LIGHT_CELL)

    paper_trained_column = FRAMES_BEFORE_VALUES.index(PAPER_TRAINED_WINDOW.frames_before)
    paper_trained_row = FRAMES_AFTER_VALUES.index(PAPER_TRAINED_WINDOW.frames_after)
    axes.add_patch(Rectangle((paper_trained_column - 0.5, paper_trained_row - 0.5), 1, 1,
                             fill=False, edgecolor=OUTLINE_COLOR, linewidth=2))

    axes.set_xlim(-0.5, len(FRAMES_BEFORE_VALUES) - 0.5)
    axes.set_ylim(len(FRAMES_AFTER_VALUES) - 0.5, -0.5)
    axes.set_xticks(range(len(FRAMES_BEFORE_VALUES)), [frames_axis_label(f) for f in FRAMES_BEFORE_VALUES])
    axes.set_yticks(range(len(FRAMES_AFTER_VALUES)), [frames_axis_label(f) for f in FRAMES_AFTER_VALUES])
    axes.set_xlabel("Frames before: past context (costs compute)")
    axes.set_ylabel("Frames after: future context (costs latency)")
    axes.tick_params(length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(
        "Moonshine Streaming Tiny: WER by encoder attention window\n"
        f"LibriSpeech test-clean, {utterance_count} utterances. Darker = more errors (log color scale).\n"
        "Outlined: the window the paper says the model was trained with.",
        fontsize=10, loc="left",
    )
    figure.tight_layout()
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(GRAPH_PATH, facecolor="white")
    print(f"Graph: {GRAPH_PATH.relative_to(REPOSITORY_ROOT)}")  # relative, so a saved log names no home folder


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--utterance-step", type=int, default=5, help="use every Nth utterance (1 = all)")
    argument_parser.add_argument("--plot-only", action="store_true", help="redraw the graph from saved results")
    arguments = argument_parser.parse_args()
    if not arguments.plot_only:
        run_sweep(arguments.utterance_step)
    plot_sweep(arguments.utterance_step)


if __name__ == "__main__":
    main()

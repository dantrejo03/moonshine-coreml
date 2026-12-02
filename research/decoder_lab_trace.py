"""Turns one Instruments trace of the V1DecoderLab app into a table: each lab function's Neural Engine block and the gap
after it, at each of the two speeds the watch's Neural Engine runs at, against the real decoder.

    .venv/bin/python research/decoder_lab_trace.py ~/trace15.trace

The app (DecoderLabRunner.swift) runs every function of packages/v1/v1_decoder_lab_float16.mlpackage in rounds, "real"
first and then the rest alphabetically, each for 5 warm-up and 40 timed steps with a pause after it. The Neural Engine
track covers the whole watch, so this works whichever app the recording was attached to. Blocks over 2 ms are the lab's
(the system's own Neural Engine work is mostly far shorter); a pause over 150 ms ends one function's run. Where the
blocks carry the function's name, that is checked against the expected order.

Block lengths fall into two groups when the Neural Engine changes speed during a run, so each function's blocks are
split at their largest jump when it is over 8%, and both groups are reported. Compare functions at the same speed.
"""

import argparse
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import coremltools

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
LAB_PACKAGE = REPOSITORY_ROOT / "packages" / "v1" / "v1_decoder_lab_float16.mlpackage"
REFERENCE_FUNCTION_NAME = "real"
ROUND_COUNT = 3  # DecoderLabRunner.roundCount
WARM_UP_STEP_COUNT = 5  # DecoderLabRunner.warmUpStepCount
TIMED_STEP_COUNT = 40  # DecoderLabRunner.timedStepCount
SHORTEST_LAB_BLOCK_MS = 2.0
LONGEST_GAP_WITHIN_A_RUN_MS = 150.0
SPEED_SPLIT_RATIO = 1.08
MINIMUM_GROUP_SHARE = 0.05
LEVEL_TOLERANCE = 0.05


def ordered_function_names(package: Path) -> list[str]:
    """DecoderLabRunner.orderedFunctionNames: "real" first, then the rest alphabetically."""
    names = [function.name for function in coremltools.utils.load_spec(str(package)).description.functions]
    return sorted(names, key=lambda name: (name != REFERENCE_FUNCTION_NAME, name))


def read_neural_engine_blocks(trace: Path) -> list[tuple[float, float, str]]:
    """(start ms, duration ms, label) of every depth-0 Neural Engine interval. xctrace writes each repeated value once
    with an id and refers back to it with ref, so refs are resolved at every level."""
    with tempfile.TemporaryDirectory() as directory:
        export = Path(directory) / "neural_engine.xml"
        xpath = '/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals-internal"]'
        with export.open("w") as output:
            subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath], stdout=output, check=True)
        node = ElementTree.parse(export).getroot().find("node")
    mnemonics = [column.findtext("mnemonic") for column in node.find("schema").findall("col")]
    elements_by_id = {}

    def resolve(element):
        if "ref" in element.attrib:
            return elements_by_id[element.attrib["ref"]]
        if "id" in element.attrib:
            elements_by_id[element.attrib["id"]] = element
        for index, child in enumerate(list(element)):
            resolved = resolve(child)
            if resolved is not child:
                element[index] = resolved
        return element

    blocks = []
    for row in node.findall("row"):
        cells = {mnemonic: resolve(cell) for mnemonic, cell in zip(mnemonics, row)}
        if cells["event-depth"].attrib.get("fmt") != "0":
            continue
        label = cells["event-label"].attrib.get("fmt", "")
        # Loading a function shows as an interval of its own ("Load: cached"), not a step.
        if "Load:" in label:
            continue
        blocks.append((int(cells["start"].text) / 1e6, int(cells["duration"].text) / 1e6, label))
    return sorted(blocks)


def split_into_runs(blocks: list[tuple[float, float, str]]) -> list[list[tuple[float, float, str]]]:
    lab_blocks = [block for block in blocks if block[1] > SHORTEST_LAB_BLOCK_MS]
    runs, current = [], [lab_blocks[0]]
    for previous, block in zip(lab_blocks, lab_blocks[1:]):
        if block[0] - (previous[0] + previous[1]) > LONGEST_GAP_WITHIN_A_RUN_MS:
            runs.append(current)
            current = []
        current.append(block)
    runs.append(current)
    # A stray long system interval on its own is not a run.
    return [run for run in runs if len(run) >= WARM_UP_STEP_COUNT + TIMED_STEP_COUNT // 2]


def fastest_level(durations: list[float]) -> tuple[float, float]:
    """The fastest clock level a function ran at, and the share of its blocks there. Block lengths sit at a few fixed
    levels about 1.2x apart and switch in stretches, with a transitional block or two between, so the level is the
    median of the blocks within LEVEL_TOLERANCE of the 10th percentile, which lies in the fastest level whenever that
    holds at least a tenth of the blocks."""
    ordered = sorted(durations)
    tenth_percentile = ordered[len(ordered) // 10]
    level = statistics.median(d for d in ordered if abs(d / tenth_percentile - 1) <= LEVEL_TOLERANCE)
    share = sum(abs(d / level - 1) <= LEVEL_TOLERANCE for d in durations) / len(durations)
    return level, share


def speed_groups(durations: list[float]) -> list[list[float]]:
    """Sorted lengths split at every jump over SPEED_SPLIT_RATIO, fastest group first, keeping groups that hold at least
    MINIMUM_GROUP_SHARE of the blocks (a few outliers aren't a speed)."""
    ordered = sorted(durations)
    groups, current = [], [ordered[0]]
    for earlier, later in zip(ordered, ordered[1:]):
        if later / earlier > SPEED_SPLIT_RATIO:
            groups.append(current)
            current = []
        current.append(later)
    groups.append(current)
    return [group for group in groups if len(group) >= MINIMUM_GROUP_SHARE * len(ordered)]


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("trace", type=Path)
    argument_parser.add_argument("--package", type=Path, default=LAB_PACKAGE)
    arguments = argument_parser.parse_args()

    function_names = ordered_function_names(arguments.package)
    runs = split_into_runs(read_neural_engine_blocks(arguments.trace))
    expected_run_count = ROUND_COUNT * len(function_names)
    if len(runs) != expected_run_count:
        raise SystemExit(
            f"found {len(runs)} runs of lab blocks, expected {ROUND_COUNT} rounds x {len(function_names)} functions = "
            f"{expected_run_count}; blocks per run: {[len(run) for run in runs]}"
        )

    durations_by_function = {name: [] for name in function_names}
    gaps_by_function = {name: [] for name in function_names}
    for run_index, run in enumerate(runs):
        function_name = function_names[run_index % len(function_names)]
        labels = {label for _, _, label in run}
        named_functions = {name for name in function_names if any(f"_{name}_" in label for label in labels)}
        if named_functions and function_name not in named_functions:
            raise SystemExit(f"run {run_index + 1} should be {function_name}, its blocks name {sorted(named_functions)}")
        if len(run) != WARM_UP_STEP_COUNT + TIMED_STEP_COUNT:
            print(f"note: run {run_index + 1} ({function_name}) has {len(run)} blocks, "
                  f"expected {WARM_UP_STEP_COUNT + TIMED_STEP_COUNT}")
        timed = run[-TIMED_STEP_COUNT:]
        durations_by_function[function_name] += [duration for _, duration, _ in timed]
        gaps_by_function[function_name] += [
            next_start - (start + duration) for (start, duration, _), (next_start, _, _) in zip(timed, timed[1:])
        ]

    reference_level, _ = fastest_level(durations_by_function[REFERENCE_FUNCTION_NAME])
    print(f"{len(runs)} runs found: {ROUND_COUNT} rounds of {len(function_names)} functions, "
          f"the last {TIMED_STEP_COUNT} steps of each timed\n")
    print(f"{'function':40s} {'fastest level':>14s} {'share':>6s} {'vs real':>8s} {'gap':>6s}   slower levels (share)")
    for function_name in function_names:
        durations = durations_by_function[function_name]
        level, share = fastest_level(durations)
        slower = [d for d in durations if d > level * (1 + LEVEL_TOLERANCE)]
        others = ", ".join(
            f"{statistics.median(group):.2f} ({len(group) / len(durations):.0%})" for group in speed_groups(slower)
        ) if len(slower) >= MINIMUM_GROUP_SHARE * len(durations) else ""
        gap = statistics.median(gaps_by_function[function_name])
        print(f"{function_name:40s} {level:11.2f} ms {share:6.0%} {level - reference_level:+8.2f} {gap:6.2f}   "
              f"{others or '-'}")


if __name__ == "__main__":
    main()

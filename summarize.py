import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from data_io import load_config, write_json


GROUPS = ("all", "single_call", "multi_call", "read_only", "state_change")
COSTS = ("model_calls", "tool_calls", "input_tokens", "output_tokens", "total_tokens", "elapsed_s")


def key(row):
    return row["task_id"], row["mode"]


def read_results(directory):
    path = directory / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def distribution(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return {"n": len(values), "median": median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def compute(directory):
    config = load_config(directory / "config.yaml")
    rows = read_results(directory)
    recorded = {key(row): row for row in rows}
    scheduled = {key(row): row for row in config["schedule"]}
    if len(recorded) != len(rows) or len(scheduled) != len(config["schedule"]) or not recorded.keys() <= scheduled.keys():
        raise ValueError("Duplicate or unscheduled episode in results")

    metrics = {"planned": len(scheduled), "recorded": len(recorded), "modes": {}}
    for mode in config["modes"]:
        mode_rows = [row for row in rows if row["mode"] == mode]
        groups = {}
        for group in GROUPS:
            n = sum(row["mode"] == mode and group in row["groups"] for row in scheduled.values())
            correct = sum(row["success"] and group in scheduled[key(row)]["groups"] for row in mode_rows)
            groups[group] = {"n": n, "successes": correct, "rate": correct / n if n else None}
        subsets = {"all": mode_rows, "success": [row for row in mode_rows if row["success"]],
                   "failure": [row for row in mode_rows if not row["success"]]}
        costs = {group: {field: distribution(subset, field) for field in COSTS} for group, subset in subsets.items()}
        successful_input_by_steps = {group: distribution([
            row for row in subsets["success"] if group in scheduled[key(row)]["groups"]
        ], "input_tokens") for group in ("single_call", "multi_call")}
        metrics["modes"][mode] = {"groups": groups, "costs": costs, "failure_reasons": dict(Counter(
            row["failure_reason"] for row in subsets["failure"])), "measured": len(mode_rows),
            "successful_input_by_steps": successful_input_by_steps}

    first, second = config["modes"]
    ids = {row["task_id"] for row in scheduled.values()}
    counts = dict.fromkeys(("both", "react_only", "plan_only", "neither"), 0)
    measured_pairs = 0
    for task_id in ids:
        pair = tuple(recorded.get((task_id, mode)) for mode in (first, second))
        measured_pairs += all(row is not None for row in pair)
        success = tuple(bool(row and row["success"]) for row in pair)
        counts[{(True, True): "both", (True, False): "react_only", (False, True): "plan_only", (False, False): "neither"}[success]] += 1
    metrics["paired"] = {**counts, "n": len(ids), "measured_pairs": measured_pairs,
                         "delta_plan_minus_react": (counts["plan_only"] - counts["react_only"]) / len(ids)}
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    metrics = compute(args.directory)
    write_json(args.directory / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False))

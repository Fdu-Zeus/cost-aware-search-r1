#!/usr/bin/env python3
"""Cross-check published 1.5B/3B aggregates without loading a model or raw NQ data."""
import csv
import json
from math import isclose
from pathlib import Path

from search_cost import answer_em_from_reward

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/completed"


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent aggregate: {label}")


def check():
    # Cost-adjusted rewards can be negative even though the answer metric is binary.
    require(answer_em_from_reward(-0.04, 2, 0.02) == 0, "unmatched after two searches")
    require(answer_em_from_reward(0.98000002, 1, 0.02) == 1, "match after one search")
    require(answer_em_from_reward(1.0, 2, 0.0) == 1, "zero-cost baseline")
    try:
        answer_em_from_reward(0.51, 1, 0.02)
    except ValueError:
        pass
    else:
        raise ValueError("Invalid nonbinary score accepted")
    config = json.loads((ROOT / "configs/evaluation_ids.json").read_text(encoding="utf-8"))
    require(len(set(config["common_ids_in_dataset_order"])) == config["rows"] == 480, "NQ IDs")
    evaluations = {}
    for file in ("phase_i", "e3", "route_a1"):
        for item in load(f"{file}_deterministic.json")["evaluations"]:
            key = (item.get("phase", "e3"), item.get("step", item.get("checkpoint_step")), item["budget"])
            require(key not in evaluations, key)
            evaluations[key] = item
    table = load("comparison.json")
    with (RESULTS / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == len(table["rows"]) == 26, "table length")
    require(len(evaluations) == table["completed_evaluations"] == 25, "evaluation count")
    require(table["failed_evaluations"] == 1, "failure count")
    print("phase                step  budget  correct        EM     calls/question")
    for row, exported in zip(table["rows"], csv_rows):
        key = (row["phase"], row["step"], row["budget"])
        for field, value in row.items():
            expected = "" if value is None else str(value)
            require(exported[field] == expected, (key, field, "CSV"))
        if row["status"] == "failed_partial":
            require(key == ("a1", 1005, 4) and row["rows"] == 256, "partial run")
            require(row["answer_em"] is None and row["correct_count"] is None, "no partial score")
            continue
        entry = evaluations.pop(key)
        n, correct = entry["rows"], entry["correct_count"]
        calls = entry["search_distribution"]
        require(n == row["rows"] == 480 and sum(calls.values()) == n, key)
        require(row["correct_count"] == correct and 0 <= correct <= n, key)
        require(isclose(row["answer_em"], correct / n), (key, "EM"))
        actual = sum(int(count) * freq for count, freq in calls.items())
        require(isclose(row["avg_search_calls"], actual / n), (key, "call count"))
        require(isclose(row["zero_search_rate"], calls.get("0", 0) / n), (key, "zero rate"))
        for field in ("answer_em", "avg_search_calls", "zero_search_rate", "avg_turns"):
            require(isclose(row[field], entry[field]), (key, field))
        if key[2] == 2:
            print(f"{key[0]:20} {key[1]:4}  {key[2]:6}  {correct:3}/{n}   {correct / n:7.2%}  {actual / n:9.3f}")
    require(not evaluations, "missing rows")
    print("Verified 25 complete evaluations. A1 step 1005 budget 4 is incomplete (256 rows, no EM).")


if __name__ == "__main__":
    check()

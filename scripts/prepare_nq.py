#!/usr/bin/env python3
"""Convert the official FlashRAG NQ JSONL split into Search-R1's parquet schema."""
from __future__ import annotations
import os

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
RAW = ROOT / "shared/datasets/search_r1/nq"
OUT = ROOT / "shared/datasets/search_r1/nq_search"
EVAL_SIZE = 500
SEED = 42


def prompt(question: str) -> str:
    question = question.strip()
    if not question.endswith("?"):
        question += "?"
    return (
        "Answer the given question. "
        "You must conduct reasoning inside <think> and </think> first every time you get new information. "
        "After reasoning, if you find you lack some knowledge, you can call a search engine by "
        "<search> query </search> and it will return the top searched results between "
        "<information> and </information>. You can search as many times as your want. "
        "If you find no further external knowledge needed, you can directly provide the answer inside "
        "<answer> and </answer>, without detailed illustrations. "
        f"For example, <answer> Beijing </answer>. Question: {question}\n"
    )


def convert(source: str) -> list[dict]:
    rows = []
    with (RAW / f"{source}.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            item = json.loads(line)
            rows.append({
                "data_source": "nq",
                "prompt": [{"role": "user", "content": prompt(item["question"])}],
                "ability": "fact-reasoning",
                "reward_model": {"style": "rule", "ground_truth": {"target": item["golden_answers"]}},
                "extra_info": {"split": source, "index": index, "source_id": item["id"]},
            })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = convert("train")
    test = convert("test")
    selected = sorted(random.Random(SEED).sample(range(len(test)), EVAL_SIZE))
    pd.DataFrame(train).to_parquet(OUT / "train.parquet", index=False)
    pd.DataFrame(test).to_parquet(OUT / "test_full.parquet", index=False)
    pd.DataFrame([test[i] for i in selected]).to_parquet(OUT / "test_500.parquet", index=False)
    (OUT / "eval_indices.json").write_text(json.dumps({
        "source_split": "test", "seed": SEED, "size": EVAL_SIZE,
        "source_count": len(test), "indices": selected,
    }, indent=2) + "\n")
    print(f"train={len(train)} test={len(test)} heldout={len(selected)}")


if __name__ == "__main__":
    main()

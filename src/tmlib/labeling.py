"""Assemble and validate label batches produced in data/labeling/labels."""

import json
from pathlib import Path

import pandas as pd

from .lexicons import TAXONOMY

LABELING_DIR = Path("data/labeling")
LABELS_DIR = LABELING_DIR / "labels"
SENTIMENTS = {"negative", "neutral", "positive"}
URGENCIES = {"low", "medium", "high"}


def validate_file(path):
    source = LABELING_DIR / path.name
    expected = [json.loads(line)["msg_id"] for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    items, problems = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        intent, sub = item.get("intent"), item.get("sub_intent")
        if intent not in TAXONOMY:
            problems.append(f"{path.name}:{item.get('msg_id')}: bad intent {intent}")
        elif sub not in TAXONOMY[intent][2]:
            problems.append(f"{path.name}:{item.get('msg_id')}: bad sub_intent {intent}/{sub}")
        if item.get("sentiment") not in SENTIMENTS:
            problems.append(f"{path.name}:{item.get('msg_id')}: bad sentiment")
        if item.get("urgency") not in URGENCIES:
            problems.append(f"{path.name}:{item.get('msg_id')}: bad urgency")
        items.append(item)
    if {item["msg_id"] for item in items} != set(expected):
        problems.append(f"{path.name}: msg_id mismatch ({len(items)} vs {len(expected)})")
    return items, problems


def assemble(save=True, verbose=True):
    sample = pd.read_parquet(LABELING_DIR / "sample.parquet")
    items, problems = [], []
    for path in sorted(LABELS_DIR.glob("*.jsonl")):
        batch_items, batch_problems = validate_file(path)
        items.extend(batch_items)
        problems.extend(batch_problems)

    frame = pd.DataFrame(items).drop_duplicates("msg_id").rename(columns={"msg_id": "conversation_id"})
    merged = sample.merge(frame, on="conversation_id", how="inner")
    if save:
        merged.to_parquet(LABELING_DIR / "labeled.parquet", index=False)
    if verbose:
        print(f"файлов: {len(list(LABELS_DIR.glob('*.jsonl')))}, строк: {len(frame)}, проблем: {len(problems)}")
        for problem in problems[:10]:
            print("  ", problem)
        print(f"размечено {len(merged)} из {len(sample)} строк выборки")
        if len(merged):
            print(f"совпадение с меткой правил: {(merged.intent == merged.primary_intent).mean():.1%}")
            print(merged.groupby(["split", "intent"]).size().unstack(0).fillna(0).astype(int).to_string())
    return merged, problems

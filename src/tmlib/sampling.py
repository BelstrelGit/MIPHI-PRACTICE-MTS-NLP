"""Stratified sampling and batch files for the labeling stage."""

import hashlib
import json

import pandas as pd
import pyarrow.parquet as pq

from .config import DATA_PROCESSED, SEED
from .data import conversations
from .lexicons import INTENT_PRIORITY
from .text import normalize_for_template

LABELING_DIR = DATA_PROCESSED.parent / "labeling"
GOLD_PATH = DATA_PROCESSED.parent / "model" / "test_gold.csv"


def _family(values):
    return values.fillna("").map(lambda text: hashlib.md5(normalize_for_template(text).encode()).hexdigest()[:12])


def gold_conversation_ids():
    if not GOLD_PATH.exists():
        return set()
    gold = pd.read_csv(GOLD_PATH)
    prefixed = set(gold.msg_id.str.extract(r"^[A-Z]+:([0-9a-f]{32})_\d+$")[0].dropna())
    plain = set(gold.msg_id[gold.msg_id.str.fullmatch(r"[0-9a-f]{32}")])
    return prefixed | plain


def frame(exclude_test=True):
    conv = conversations(verbose=False)
    conv = conv[conv.n_client > 0].copy()
    if exclude_test:
        conv = conv[~conv.conversation_id.isin(gold_conversation_ids())]
    conv["family"] = _family(conv.opening)
    conv["labels"] = conv.intents.fillna("").str.split("|")
    return conv


def _pool(conv, label, kind):
    if kind == "primary":
        return conv[conv.primary_intent == label]
    if kind == "multilabel":
        return conv[(conv.primary_intent != label) & conv.labels.map(lambda items: label in items)]
    if kind == "hint":
        return conv[(conv.primary_intent != label) & (conv.product_hint == label)]
    raise ValueError(kind)


def draw(conv, n_per_class, mix=(0.6, 0.3, 0.1), random_state=SEED, exclude_ids=None, exclude_families=None):
    if exclude_ids:
        conv = conv[~conv.conversation_id.isin(exclude_ids)]
    if exclude_families:
        conv = conv[~conv.family.isin(exclude_families)]

    picked, used_ids, used_families = [], set(), set()
    for label in INTENT_PRIORITY:
        need = n_per_class
        plans = [("primary", int(round(need * mix[0]))), ("multilabel", int(round(need * mix[1]))),
                 ("hint", int(round(need * mix[2])))]
        plans.append(("primary", need - sum(count for _, count in plans)))
        for kind, count in plans:
            if count <= 0:
                continue
            pool = _pool(conv, label, kind)
            pool = pool[~pool.conversation_id.isin(used_ids) & ~pool.family.isin(used_families)]
            if pool.empty:
                continue
            take = pool.sample(min(count, len(pool)), random_state=random_state)
            for row in take.itertuples():
                if row.family in used_families:
                    continue
                picked.append({"conversation_id": row.conversation_id, "target_label": label, "stratum": kind})
                used_ids.add(row.conversation_id)
                used_families.add(row.family)
    return pd.DataFrame(picked)


def context_turns(conversation_ids, max_turns=2):
    ids = set(conversation_ids)
    frames = []
    reader = pq.ParquetFile(DATA_PROCESSED / "messages.parquet")
    for batch in reader.iter_batches(batch_size=500_000, columns=["conversation_id", "turn", "speaker", "text"]):
        part = batch.to_pandas()
        part = part[part.conversation_id.isin(ids) & (part.speaker == "agent")]
        if len(part):
            frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["conversation_id", "turn", "speaker", "text"])
    turns = pd.concat(frames, ignore_index=True).sort_values(["conversation_id", "turn"])
    return turns.groupby("conversation_id", sort=False, group_keys=False).head(max_turns)


def _draw_label(conv, label, want, used_ids, used_families, random_state, mix=(0.6, 0.3, 0.1)):
    plans = [("primary", int(round(want * mix[0]))), ("multilabel", int(round(want * mix[1]))),
             ("hint", int(round(want * mix[2])))]
    plans.append(("primary", want - sum(count for _, count in plans)))
    picked = []
    for kind, count in plans:
        if count <= 0:
            continue
        pool = _pool(conv, label, kind)
        pool = pool[~pool.conversation_id.isin(used_ids) & ~pool.family.isin(used_families)]
        if pool.empty:
            continue
        for row in pool.sample(min(count, len(pool)), random_state=random_state).itertuples():
            if row.family in used_families or len(picked) >= want:
                continue
            picked.append({"conversation_id": row.conversation_id, "target_label": label, "stratum": kind})
            used_ids.add(row.conversation_id)
            used_families.add(row.family)
    return picked


def extend(sample, targets, split, oversample=1.4, batch_size=100, random_state=SEED + 11, verbose=True):
    conv = frame()
    used_ids = set(sample.conversation_id)
    used_families = set(conv.loc[conv.conversation_id.isin(used_ids), "family"])
    counts = pd.read_parquet(LABELING_DIR / "labeled.parquet").query("split == @split").groupby("intent").size()

    picked = []
    for label, target in sorted(targets.items()):
        deficit = target - int(counts.get(label, 0))
        if deficit <= 0:
            continue
        want = int(deficit * oversample) + 5
        picked.extend(_draw_label(conv, label, want, used_ids, used_families, random_state))
        if verbose:
            print(f"  {label:<22} нужно {deficit:>4}, набрано {sum(1 for row in picked if row['target_label'] == label):>4}")

    rows = pd.DataFrame(picked)
    if rows.empty:
        return sample, []
    rows["split"] = split
    meta = conversations(verbose=False).set_index("conversation_id")
    rows = rows.join(meta[["problem_text", "opening", "primary_intent", "product_hint"]], on="conversation_id")
    ctx_text = context_turns(rows.conversation_id).groupby("conversation_id").text.apply(
        lambda texts: " ".join(part.strip() for part in texts))
    rows["context"] = rows.conversation_id.map(ctx_text).fillna("")

    updated = pd.concat([sample, rows], ignore_index=True)
    updated.to_parquet(LABELING_DIR / "sample.parquet", index=False)

    prefix = f"top_{split}"
    existing = len(list(LABELING_DIR.glob(f"{prefix}_*.jsonl")))
    rows = rows.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    files = []
    for number, start in enumerate(range(0, len(rows), batch_size), start=existing + 1):
        chunk = rows.iloc[start:start + batch_size]
        name = f"{prefix}_{number:02d}.jsonl"
        with open(LABELING_DIR / name, "w", encoding="utf-8") as handle:
            for row in chunk.itertuples():
                handle.write(json.dumps({"msg_id": row.conversation_id, "context": row.context,
                                         "text": row.problem_text}, ensure_ascii=False) + "\n")
        files.append({"file": name, "rows": len(chunk)})
    if verbose:
        print(f"{split}: добавлено {len(rows)} строк в {len(files)} батчах, всего выборка {len(updated)}")
    return updated, files


def build(n_per_class=200, n_dev=25, batch_size=50, verbose=True):
    LABELING_DIR.mkdir(parents=True, exist_ok=True)
    conv = frame()
    train = draw(conv, n_per_class=n_per_class, random_state=SEED)
    train_families = set(conv.loc[conv.conversation_id.isin(train.conversation_id), "family"])
    dev = draw(conv, n_per_class=n_dev, random_state=SEED + 1,
               exclude_ids=set(train.conversation_id), exclude_families=train_families)
    train["split"] = "train"
    dev["split"] = "dev"
    sample = pd.concat([train, dev], ignore_index=True)

    meta = conversations(verbose=False).set_index("conversation_id")
    sample = sample.join(meta[["problem_text", "opening", "primary_intent", "product_hint"]], on="conversation_id")
    ctx_text = context_turns(sample.conversation_id).groupby("conversation_id").text.apply(
        lambda texts: " ".join(part.strip() for part in texts))
    sample["context"] = sample.conversation_id.map(ctx_text).fillna("")
    sample.to_parquet(LABELING_DIR / "sample.parquet", index=False)

    batches = []
    for split, part in sample.groupby("split", sort=False):
        part = part.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        for number, start in enumerate(range(0, len(part), batch_size), start=1):
            chunk = part.iloc[start:start + batch_size]
            name = f"{split}_{number:02d}.jsonl"
            with open(LABELING_DIR / name, "w", encoding="utf-8") as handle:
                for row in chunk.itertuples():
                    handle.write(json.dumps({"msg_id": row.conversation_id, "context": row.context,
                                             "text": row.problem_text}, ensure_ascii=False) + "\n")
            batches.append({"file": name, "split": split, "rows": len(chunk)})

    pd.DataFrame(batches).to_json(LABELING_DIR / "batches.json", orient="records", indent=1)
    if verbose:
        print(f"sample: {len(sample):,} (train {len(train):,}, dev {len(dev):,}), batches {len(batches)}")
        print(sample.groupby(["target_label", "split"]).size().unstack(1).fillna(0).astype(int).to_string())
    return sample, batches

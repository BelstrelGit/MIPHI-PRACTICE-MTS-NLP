"""Download, cache and load the telecom corpus with derived conversation-level features."""

import csv
import json
import statistics
import time
from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from .config import DATA_PROCESSED, DATA_RAW, RAW_FILES, RAW_URL, REPO_ID, SEED
from .lexicons import COMPILED, INTENT_PRIORITY, TAXONOMY

CONVERSATIONS_PATH = DATA_PROCESSED / "conversations.parquet"
MESSAGES_PATH = DATA_PROCESSED / "messages.parquet"
INVENTORY_PATH = DATA_PROCESSED / "inventory.parquet"
META_PATH = DATA_PROCESSED / "meta.json"

MESSAGE_SCHEMA = pa.schema([
    ("conversation_id", pa.string()),
    ("turn", pa.int32()),
    ("speaker", pa.string()),
    ("date_time", pa.string()),
    ("text", pa.string()),
])

TRIAGE_MESSAGES = 3
TRIAGE_CHARS = 700
DIALOGUE_CHARS = 1500
AGENT_CHARS = 2000


def ensure_raw(verbose=True):
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        path = DATA_RAW / name
        if path.exists() and path.stat().st_size > 1_000_000:
            if verbose:
                print(f"{name}: {path.stat().st_size / 1e6:.0f} MB, cached")
            continue
        _download(name, path, verbose)
    return [DATA_RAW / name for name in RAW_FILES]


def _download(name, path, verbose):
    url = RAW_URL.format(repo=REPO_ID, name=name)
    part = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done = 0
        with open(part, "wb") as handle:
            for chunk in response.iter_content(1 << 22):
                handle.write(chunk)
                done += len(chunk)
                if verbose and total and done % (100 << 20) < (1 << 22):
                    print(f"  {name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    part.replace(path)
    if verbose:
        print(f"{name}: {path.stat().st_size / 1e6:.0f} MB downloaded")


def _iter_raw_rows(paths):
    for path in paths:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            yield from reader


def _is_verification(text):
    return bool(COMPILED["verification"].search(text)) and len(text.split()) < 14


def _is_substantive(text):
    stripped = text.strip()
    if len(stripped.split()) < 4:
        return False
    return not COMPILED["polite_only"].match(stripped) and not _is_verification(stripped)


def _triage_messages(client_texts):
    picked = [text.strip() for text in client_texts if _is_substantive(text)][:TRIAGE_MESSAGES]
    return picked or client_texts[:1]


def _first_match(rules, text):
    if not text:
        return None
    for name in INTENT_PRIORITY:
        if name in rules and rules[name].search(text):
            return name
    return None


def _normalize_phrase(text):
    text = " ".join(text.strip().lower().split())
    return text.removeprefix("a ").removeprefix("an ").removeprefix("the ").removeprefix("some ")


def _sentiment_counts(text):
    stripped = COMPILED["negation"].sub(" ", text)
    return len(COMPILED["sent_neg"].findall(stripped)), len(COMPILED["sent_pos"].findall(stripped))


def _sentiment_label(negative, positive):
    if negative > positive:
        return "negative"
    if positive > negative:
        return "positive"
    return "neutral"


def _conversation_record(acc, inventory):
    client_texts = acc["client_texts"]
    agent_texts = acc["agent_texts"]
    triage = _triage_messages(client_texts) if client_texts else []
    problem_text = " ".join(triage)[:TRIAGE_CHARS]
    dialogue_client = " ".join(client_texts)[:DIALOGUE_CHARS]
    agent_text = " ".join(agent_texts)[:AGENT_CHARS]
    scanning_text = f"{problem_text} {dialogue_client}"[:DIALOGUE_CHARS]

    about = COMPILED["calling_about"].search(client_texts[0]) if client_texts else None
    about = about or COMPILED["calling_about"].search(dialogue_client)
    issue_object = COMPILED["issue_with"].search(dialogue_client)
    calling_about = _normalize_phrase(about.group(1)) if about else ""
    service_mention = _normalize_phrase(issue_object.group(1)) if issue_object else ""

    product_hint = _first_match(COMPILED["product"], calling_about)
    issue_intent = _first_match(COMPILED["issue"], problem_text)
    primary_intent = issue_intent or "general_inquiry"
    evidence = "issue" if issue_intent else "none"

    intents = [name for name in INTENT_PRIORITY if name in COMPILED["issue"] and COMPILED["issue"][name].search(scanning_text)]
    subintents = [name for name, rx in COMPILED["subintent"].get(primary_intent, {}).items() if rx.search(scanning_text)]

    urgency = {name: int(bool(rx.search(problem_text))) for name, rx in COMPILED["urgency"].items()}
    neg, pos = _sentiment_counts(problem_text)
    neg_all, pos_all = _sentiment_counts(dialogue_client)
    end_neg, end_pos = _sentiment_counts(" ".join(client_texts[-2:]))
    actions = {name: int(bool(rx.search(agent_text))) for name, rx in COMPILED["agent_action"].items()}
    urgency_score = sum(urgency.values())

    for kind, regex, text in (("device", COMPILED["device"], dialogue_client),
                              ("location", COMPILED["location"], dialogue_client),
                              ("period", COMPILED["period"], problem_text),
                              ("money", COMPILED["money"], dialogue_client),
                              ("emotion_marker", COMPILED["emotion_stage"], f"{dialogue_client} {agent_text}")):
        for value in regex.findall(text):
            inventory[(kind, value.strip().lower() if kind != "device" else value.strip())] += 1
    if calling_about:
        inventory[("calling_about", calling_about)] += 1
    if service_mention:
        inventory[("issue_object", service_mention)] += 1

    start_ts = pd.Timestamp(acc["timestamps"][0])
    end_ts = pd.Timestamp(acc["timestamps"][-1])

    return {
        "conversation_id": acc["cid"],
        "start_ts": start_ts,
        "month": acc["timestamps"][0][:7],
        "weekday": start_ts.day_name(),
        "hour": start_ts.hour,
        "n_msgs": acc["n_msgs"],
        "n_client": len(client_texts),
        "n_agent": len(agent_texts),
        "first_speaker": acc["first_speaker"],
        "duration_sec": (end_ts - start_ts).total_seconds(),
        "client_chars": sum(len(text) for text in client_texts),
        "opening": (client_texts[0] if client_texts else "")[:400],
        "problem_text": problem_text,
        "calling_about": calling_about,
        "service_mention": service_mention,
        "primary_intent": primary_intent,
        "intent_evidence": evidence,
        "product_hint": product_hint or "",
        "intents": "|".join(intents),
        "n_intent_hits": len(intents),
        "subintents": "|".join(subintents),
        "sent_neg": neg,
        "sent_pos": pos,
        "sentiment": _sentiment_label(neg, pos),
        "sent_neg_all": neg_all,
        "sent_pos_all": pos_all,
        "sentiment_dialogue": _sentiment_label(neg_all, pos_all),
        "satisfied_at_end": int(end_pos > end_neg),
        "has_politeness": int(bool(COMPILED["politeness"].search(dialogue_client))),
        "urg_score": urgency_score,
        "urgency_level": "high" if urgency_score >= 2 else "medium" if urgency_score == 1 else "low",
        **{f"urg_{name}": value for name, value in urgency.items()},
        **{f"act_{name}": value for name, value in actions.items()},
        "churn_risk": int(bool(COMPILED["churn"].search(dialogue_client))),
        "has_verification": int(bool(COMPILED["verification"].search(f"{dialogue_client} {agent_text}"))),
        "mentions_device": int(bool(COMPILED["device"].search(scanning_text))),
        "mentions_location": int(bool(COMPILED["location"].search(scanning_text))),
        "mentions_period": int(bool(COMPILED["period"].search(scanning_text))),
        "mentions_money": int(bool(COMPILED["money"].search(scanning_text))),
    }


def _write_messages(paths, verbose):
    writer = pq.ParquetWriter(MESSAGES_PATH, MESSAGE_SCHEMA, compression="zstd")
    buffer = {"conversation_id": [], "turn": [], "speaker": [], "date_time": [], "text": []}

    def flush():
        if buffer["text"]:
            writer.write_table(pa.table(buffer, schema=MESSAGE_SCHEMA))
            for values in buffer.values():
                values.clear()

    current, turn, lengths = None, 0, {"client": [], "agent": []}
    for conversation_id, speaker, date_time, text in _iter_raw_rows(paths):
        turn = turn + 1 if conversation_id == current else 0
        current = conversation_id
        lengths[speaker].append(len(text))
        for key, value in (("conversation_id", conversation_id), ("turn", turn), ("speaker", speaker),
                           ("date_time", date_time), ("text", text)):
            buffer[key].append(value)
        if len(buffer["text"]) >= 250_000:
            flush()
    flush()
    writer.close()
    if verbose:
        print(f"messages.parquet: {sum(len(v) for v in lengths.values()):,} rows")
    return lengths


def _write_features(verbose):
    inventory = Counter()
    records = []
    acc = None

    def close():
        nonlocal acc
        if acc is not None and acc["n_msgs"]:
            records.append(_conversation_record(acc, inventory))
        acc = None

    reader = pq.ParquetFile(MESSAGES_PATH)
    for batch in reader.iter_batches(batch_size=200_000, columns=["conversation_id", "speaker", "date_time", "text"]):
        frame = batch.to_pandas()
        for conversation_id, speaker, date_time, text in frame.itertuples(index=False, name=None):
            if acc is None or conversation_id != acc["cid"]:
                close()
                acc = {"cid": conversation_id, "n_msgs": 0, "client_texts": [], "agent_texts": [],
                       "timestamps": [], "first_speaker": speaker}
            acc["n_msgs"] += 1
            acc["timestamps"].append(date_time)
            (acc["client_texts"] if speaker == "client" else acc["agent_texts"]).append(text)
    close()

    frame = pd.DataFrame(records)
    frame["start_ts"] = pd.to_datetime(frame["start_ts"])
    frame.to_parquet(CONVERSATIONS_PATH, index=False)
    pd.DataFrame([(kind, value, count) for (kind, value), count in inventory.items()],
                 columns=["kind", "value", "count"]).to_parquet(INVENTORY_PATH, index=False)
    if verbose:
        print(f"conversations.parquet: {len(frame):,} rows, {len(inventory):,} inventory entries")
    return frame


def build(force=False, verbose=True):
    if not force and CONVERSATIONS_PATH.exists() and MESSAGES_PATH.exists() and META_PATH.exists():
        meta_info = json.loads(META_PATH.read_text(encoding="utf-8"))
        if verbose:
            print(f"cache ready: {meta_info['conversations']:,} conversations, {meta_info['messages']:,} messages "
                  f"(built in {meta_info['build_seconds']:.0f}s)")
        return meta_info

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    started = time.time()
    paths = ensure_raw(verbose=verbose)
    lengths = _write_messages(paths, verbose)
    frame = _write_features(verbose)

    meta_info = {
        "conversations": len(frame),
        "messages": int(frame["n_msgs"].sum()),
        "client_messages": int(frame["n_client"].sum()),
        "agent_messages": int(frame["n_agent"].sum()),
        "client_len_mean": round(statistics.mean(lengths["client"]), 2),
        "client_len_median": statistics.median(lengths["client"]),
        "client_len_p95": sorted(lengths["client"])[int(len(lengths["client"]) * 0.95)],
        "agent_len_mean": round(statistics.mean(lengths["agent"]), 2),
        "agent_len_median": statistics.median(lengths["agent"]),
        "build_seconds": round(time.time() - started, 1),
        "raw_bytes": {name: (DATA_RAW / name).stat().st_size for name in RAW_FILES},
    }
    META_PATH.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
    if verbose:
        print(f"done in {meta_info['build_seconds']:.0f}s")
    return meta_info


def conversations(force=False, verbose=True):
    build(force=force, verbose=verbose)
    return pd.read_parquet(CONVERSATIONS_PATH)


def messages(columns=None):
    build(verbose=False)
    return pd.read_parquet(MESSAGES_PATH, columns=columns)


def inventory():
    build(verbose=False)
    return pd.read_parquet(INVENTORY_PATH)


def client_turns(conversation_ids, max_turns=6):
    build(verbose=False)
    wanted = set(conversation_ids)
    frames = []
    for batch in pq.ParquetFile(MESSAGES_PATH).iter_batches(
            batch_size=250_000, columns=["conversation_id", "turn", "speaker", "text"]):
        frame = batch.to_pandas()
        frame = frame[frame["conversation_id"].isin(wanted) & (frame["speaker"] == "client")]
        if len(frame):
            frames.append(frame)
    columns = ["conversation_id", "turn", "speaker", "text"]
    if not frames:
        return pd.DataFrame(columns=columns)
    turns = pd.concat(frames, ignore_index=True).sort_values(["conversation_id", "turn"])
    return turns.groupby("conversation_id", sort=False, group_keys=False).head(max_turns)


def duplicate_stats():
    build(verbose=False)
    seen = set()
    total = 0
    for batch in pq.ParquetFile(MESSAGES_PATH).iter_batches(batch_size=250_000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            total += 1
            seen.add(hash(text))
    return {"messages": total, "unique_messages": len(seen), "duplicate_share": 1 - len(seen) / total}


def meta():
    build(verbose=False)
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def taxonomy_frame():
    return pd.DataFrame(
        [(name, label, description, "|".join(sub_intents))
         for name, (label, description, sub_intents) in TAXONOMY.items()],
        columns=["intent", "label_ru", "description_ru", "sub_intents"],
    ).set_index("intent")


def transcripts(n=4, intent=None, random_state=SEED):
    frame = conversations(verbose=False)
    pool = frame if intent is None else frame[frame["primary_intent"] == intent]
    sample = pool.sample(min(n, len(pool)), random_state=random_state)
    turns = messages(columns=["conversation_id", "turn", "speaker", "text"])
    turns = turns[turns["conversation_id"].isin(sample["conversation_id"])]
    turns = turns.merge(sample[["conversation_id", "primary_intent"]], on="conversation_id")
    return turns.sort_values(["conversation_id", "turn"]).reset_index(drop=True)


def sample_messages(n=150_000, random_state=SEED):
    turns = messages(columns=["conversation_id", "speaker", "date_time", "text"])
    if n < len(turns):
        turns = turns.sample(n, random_state=random_state)
    turns = turns.copy()
    turns["chars"] = turns["text"].str.len()
    turns["tokens"] = turns["text"].str.split().str.len()
    return turns.reset_index(drop=True)

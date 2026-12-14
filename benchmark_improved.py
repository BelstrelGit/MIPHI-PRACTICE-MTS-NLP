"""Compare fixed NLP checkpoints and RAG variants. Run from repository root."""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import pandas as pd
import torch
from improved_rag import ImprovedTriage, VARIANTS, MODELS, CE_REVISION
from rag_policy import BINARY, FOUR

def metrics(rows):
    df = pd.DataFrame(rows)
    result = []
    for (split, variant), g in df.groupby(["split", "variant"]):
        eligible = g[g.gold_ids.map(bool)]
        answered = g[g.reaction.eq("answer")]
        eligible_answers = answered[answered.gold_ids.map(bool)]
        def hit(row, k):
            return bool(set(row.gold_ids) & {a["article_id"] for a in row.articles[:k]})
        result.append({"split": split, "variant": variant, "n": len(g), "eligible": len(eligible),
                       **{f"hit_at_{k}": eligible.apply(lambda r: hit(r, k), axis=1).mean() if len(eligible) else None for k in (1,3,5)},
                       "coverage": len(answered)/len(g),
                       "answer_count": len(answered),
                       "clarify_count": int(g.reaction.eq("clarify").sum()),
                       "escalate_count": int(g.reaction.eq("escalate").sum()),
                       "abstain_count": int(g.reaction.eq("abstain").sum()),
                       "wrong_article_count_eligible": int((~eligible_answers.article_correct).sum()),
                       "answer_without_gold_count": len(answered)-len(eligible_answers),
                       "article_precision_proxy": eligible_answers.article_correct.mean() if len(eligible_answers) else None,
                       "correct_article_count": int(g.article_correct.sum()),
                       "correct_article_rate_all": g.article_correct.mean(),
                       "invalid_output_rate": g.status.str.startswith(("invalid", "mixed")).mean(),
                       "invalid_output_count": int(g.status.str.startswith(("invalid", "mixed")).sum()),
                       "latency_p50_ms": g.latency_ms.quantile(.5), "latency_p95_ms": g.latency_ms.quantile(.95)})
    return pd.DataFrame(result)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--split", choices=["dev","test"], default="dev")
    p.add_argument("--n", type=int, default=60, help="0 means all")
    p.add_argument("--out", default="benchmark_results")
    p.add_argument("--checkpoints", default="checkpoints")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    checkpoints = Path(args.checkpoints)
    manifest = json.loads((checkpoints/"model_origin.json").read_text())
    for name, sha in manifest["model_sha256"].items():
        assert hashlib.sha256((checkpoints/name).read_bytes()).hexdigest() == sha, name
    kb_path = Path("data/kb/articles.json")
    query_path = Path(f"data/kb/queries_{args.split}.csv")
    df = pd.read_csv(query_path, keep_default_na=False)
    assert df.msg_id.is_unique
    if args.n:
        df = df.sample(min(args.n, len(df)), random_state=42)
    config = {"git_sha": subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
              "models": MODELS, "ce_revision": CE_REVISION, "precision": "FP16",
              "variants": args.variants, "split": args.split, "query_ids": df.msg_id.tolist(),
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [kb_path, query_path]},
              "checkpoint_sha256": manifest["model_sha256"], "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "seed": 42, "history": "none: source queries are standalone",
              "prompt_sha256": {"V3": hashlib.sha256(BINARY.encode()).hexdigest(),
                                "V4": hashlib.sha256(FOUR.encode()).hexdigest()}}
    (out/"config.json").write_text(json.dumps(config, indent=2))
    triage = ImprovedTriage(checkpoints, kb_path)
    rows = []
    for variant in sorted(set(args.variants)):
        triage.load_generator("3b" if variant in ("V0","V1") else "4b")
        for index, record in enumerate(df.itertuples(index=False), 1):
            result = triage.run_variant(record.text, variant)
            gold = triage.sub_to_articles.get(record.true_sub_intent, [])
            row = {"query_id": record.msg_id, "split": args.split, "question": record.text,
                   "gold_ids": gold, "article_correct": result["reaction"] == "answer" and result["article_id"] in gold,
                   **result}
            rows.append(row)
            with (out/"predictions.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
            if index % 10 == 0 or index == len(df):
                print(f"{variant}: {index}/{len(df)}", flush=True)
        print(metrics(rows).to_string(index=False), flush=True)
    metrics(rows).to_csv(out/"metrics.csv", index=False)
    review = [{"query_id": r["query_id"], "question": r["question"], "draft": r["draft"],
               "sources": json.dumps([triage.by_id[a["article_id"]] for a in r["articles"]], ensure_ascii=False),
               "variant": r["variant"]} for r in rows]
    random.Random(42).shuffle(review)
    for i, r in enumerate(review):
        r["review_id"] = f"R{i+1:04d}"
    pd.DataFrame([{k:r[k] for k in ("review_id","query_id","variant")} for r in review]).to_csv(out/"review_key.csv", index=False)
    pd.DataFrame([{**{k:r[k] for k in ("review_id","question","draft","sources")},
                   "correctness":"","groundedness":"","relevance":""} for r in review]).to_csv(out/"manual_review.csv", index=False)

if __name__ == "__main__":
    main()

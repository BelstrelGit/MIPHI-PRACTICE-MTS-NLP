import ast
import json

import pandas as pd

articles = pd.DataFrame(json.loads(open("data/kb/articles.json", encoding="utf-8").read()))
by_id = articles.set_index("article_id")
sub_to_articles = {}
for row in articles.itertuples():
    for sub in row.sub_intents:
        sub_to_articles.setdefault(sub, []).append(row.article_id)

drafts = pd.read_csv("data/external/drafts.csv")
drafts["answerable"] = drafts.answerable.astype(bool)
drafts["retrieved"] = drafts.retrieved.map(lambda value: ast.literal_eval(value) if isinstance(value, str) else value)
drafts["chosen_ok"] = drafts.chosen_ok.astype(bool)

answered = drafts[drafts.answerable].copy()
answered["in_bucket"] = [row.chosen in sub_to_articles.get(row.pred_sub_intent, [])
                         for row in answered.itertuples()]
answered["bucket_size"] = [len(sub_to_articles.get(row.pred_sub_intent, [])) for row in answered.itertuples()]

print(f"ответов: {len(answered)} | отказов: {int((~drafts.answerable).sum())}")
print()
print("откуда Qwen взял статью:")
print(answered.in_bucket.value_counts().rename({True: "из бакета (предсказанный подтип)",
                                                False: "из добора (другой подтип)"}).to_string())
print()
print("точность выбора:")
print(answered.groupby("in_bucket").chosen_ok.agg(["size", "mean"]).round(3).to_string())
print()
print("размер бакета у отвеченных:")
print(answered.bucket_size.value_counts().sort_index().to_string())
print()
print("среди строк с бакетом из 1 статьи:")
single = answered[answered.bucket_size == 1]
print(f"  ответов {len(single)} | из них выбрали не ту статью {int((~single.in_bucket).sum())} | "
      f"точность {single.chosen_ok.mean():.3f}")

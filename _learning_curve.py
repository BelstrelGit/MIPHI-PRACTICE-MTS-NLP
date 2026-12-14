import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion

warnings.filterwarnings("ignore")

train = pd.read_csv("data/model/train.csv")
test = pd.read_csv("data/model/test_gold.csv")
classes = sorted(set(train.sub_intent))


def labels_for(split):
    counts = split.sub_intent.value_counts()
    return [label for label in classes if label != "other" and counts.get(label, 0) >= 5]


def vectorizer():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 strip_accents="unicode")),
    ])


rng = np.random.default_rng(0)
for share in (0.25, 0.5, 0.75, 1.0):
    index = rng.choice(len(train), size=int(len(train) * share), replace=False)
    subset = train.iloc[index]
    pipe = vectorizer()
    X = pipe.fit_transform(subset.text.fillna(""))
    model = LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000).fit(X, subset.sub_intent)
    prediction = model.predict(pipe.transform(test.text.fillna("")))
    print(f"доля train {share:.0%} ({len(subset)} строк) | test macro-F1 "
          f"{f1_score(test.sub_intent, prediction, labels=labels_for(test), average='macro', zero_division=0):.3f} "
          f"| точность {(prediction == test.sub_intent).mean():.3f}")

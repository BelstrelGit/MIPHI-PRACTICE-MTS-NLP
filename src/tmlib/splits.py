"""Grouping by text similarity (union-find) and split rebuilding."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .lexicons import INTENT_PRIORITY


def _find(parents, index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def _union(parents, left, right):
    root_left, root_right = _find(parents, left), _find(parents, right)
    if root_left != root_right:
        parents[root_right] = root_left


def similar_groups(texts, threshold=0.86, analyzer="char_wb", ngram_range=(3, 5), block=256, verbose=False):
    """Union-find over exact-duplicate texts and near-duplicates by cosine of char n-grams."""
    texts = ["" if text is None else str(text) for text in texts]
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, dtype=np.float32)
    features = vectorizer.fit_transform(texts)
    parents = list(range(len(texts)))

    first_seen = {}
    for index, text in enumerate(texts):
        key = " ".join("#" if token.isdigit() else token.lower() for token in text.split())
        if key in first_seen:
            _union(parents, first_seen[key], index)
        else:
            first_seen[key] = index

    pairs = 0
    for offset in range(0, len(texts), block):
        scores = (features[offset:offset + block] @ features.T).tocoo()
        close = scores.data >= threshold
        for row, column in zip(scores.row[close], scores.col[close]):
            left = offset + int(row)
            if left < int(column):
                _union(parents, left, int(column))
                pairs += 1
    groups = np.array([_find(parents, index) for index in range(len(texts))])
    if verbose:
        print(f"пар выше порога {threshold}: {pairs}, групп: {len(set(groups))} из {len(texts)} строк")
    return groups


def cross_split_pairs(texts, splits, threshold=0.86, analyzer="char_wb", ngram_range=(3, 5), block=256):
    """Count near-duplicate pairs whose two rows fell into different splits."""
    texts = ["" if text is None else str(text) for text in texts]
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, dtype=np.float32)
    features = vectorizer.fit_transform(texts)
    splits = np.asarray(splits)
    pairs = 0
    for offset in range(0, len(texts), block):
        scores = (features[offset:offset + block] @ features.T).tocoo()
        close = scores.data >= threshold
        for row, column in zip(scores.row[close], scores.col[close]):
            left, right = offset + int(row), int(column)
            if left < right and splits[left] != splits[right]:
                pairs += 1
    return pairs


def rebuild(frame, n_splits=7, seed=42, threshold=0.86, verbose=True):
    """Stratified group split over near-duplicate groups; fold 0 becomes dev."""
    groups = similar_groups(frame.text.tolist(), threshold=threshold, verbose=verbose)
    frame = frame.copy()
    frame["group"] = groups

    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    split = np.empty(len(frame), dtype=object)
    for fold, (_, indices) in enumerate(folds.split(frame, frame.intent, frame.group)):
        split[indices] = "dev" if fold == 0 else "train"
    frame["split_new"] = split

    overlap = frame.groupby("group").split_new.nunique()
    if verbose:
        sizes = frame.split_new.value_counts().to_dict()
        print(f"новые сплиты: {sizes}")
        print(f"групп, попавших в оба сплита: {int((overlap > 1).sum())}")
        print(f"размер группы: медиана {int(frame.group.value_counts().median())}, "
              f"максимум {int(frame.group.value_counts().max())}, групп с >1 строки: {int((frame.group.value_counts() > 1).sum())}")
    return frame


def test_leakage(sample_texts, sample_ids, test_texts, test_ids, threshold=0.86, verbose=True):
    """How many sample rows are near-duplicates of gold-test rows."""
    texts = list(sample_texts) + list(test_texts)
    groups = similar_groups(texts, threshold=threshold)
    left = pd.DataFrame({"id": list(sample_ids), "group": groups[:len(sample_texts)]})
    right = pd.DataFrame({"id": list(test_ids), "group": groups[len(sample_texts):]})
    test_groups = set(right.group)
    leaked = left[left.group.isin(test_groups)]
    if verbose:
        print(f"строк выборки, попавших в одну группу с тестом: {len(leaked)} из {len(left)} ({len(leaked)/len(left):.1%})")
    return leaked, groups

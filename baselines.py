"""Two cheap opponents: the most common label, and TF-IDF with logistic regression."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

BASELINES = ["most_common", "tfidf_logreg"]


def make_baseline(name: str, seed: int = 0) -> Pipeline:
    if name == "most_common":
        return make_pipeline(
            TfidfVectorizer(), DummyClassifier(strategy="most_frequent")
        )
    if name == "tfidf_logreg":
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=10.0, random_state=seed),
        )
    raise ValueError(f"Unknown baseline: {name}")


def fit_baseline(name: str, texts, labels, seed: int = 0) -> Pipeline:
    model = make_baseline(name, seed)
    model.fit(list(texts), list(labels))
    return model

"""The defender's spam filter: TF-IDF over words followed by logistic regression."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_filter(texts: Iterable[str], labels: Iterable[int], seed: int = 42) -> Pipeline:
    """Fit a word-level spam filter. Label 1 means spam."""
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=seed
                ),
            ),
        ]
    )
    pipe.fit(list(texts), list(labels))
    return pipe


def spam_probability(pipe: Pipeline, texts: list[str]) -> np.ndarray:
    """Probability that each text is spam. Empty input returns an empty array."""
    if not texts:
        return np.empty(0)
    return pipe.predict_proba(texts)[:, 1]


def ham_lexicon(pipe: Pipeline, n: int) -> list[str]:
    """The n vocabulary words that push a prediction hardest towards ham.

    The attacker uses these as candidate words to insert, so the list is
    derived from the filter the attacker is facing (white-box assumption).
    """
    vocab = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(coef)  # most negative coefficient = most ham-indicative
    return [str(vocab[i]) for i in order[:n]]

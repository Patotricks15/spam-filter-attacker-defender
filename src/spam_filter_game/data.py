"""Loading and splitting the SMS Spam Collection CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {"ham": 0, "spam": 1}


def load_sms_csv(path: str | Path) -> pd.DataFrame:
    """Return a DataFrame with columns ``text`` and ``label`` (0 = ham, 1 = spam).

    Only the two labelled columns of the Kaggle export are read; the empty
    trailing columns are ignored. Exact duplicate texts are dropped so that the
    same message cannot appear in both train and test splits.
    """
    raw = pd.read_csv(path, encoding="latin-1", usecols=["v1", "v2"])
    df = raw.rename(columns={"v1": "label_name", "v2": "text"})
    unknown = set(df["label_name"].dropna().unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Unexpected labels in {path}: {sorted(unknown)}")
    df = df.dropna(subset=["label_name", "text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df.drop_duplicates(subset="text", keep="first")
    df["label"] = df["label_name"].map(LABEL_MAP).astype(int)
    return df[["text", "label"]].reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame, test_size: float = 0.3, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)

"""Load the tickets, make the one fixed split, and draw small training samples."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["billing", "bike_fault", "station", "account"]
SPLIT_SEED = 42
OWN_MESSAGES_PATH = Path("data/own_messages.csv")


def _to_frame(raw) -> pd.DataFrame:
    """Turn whatever make_tickets() returns into a text/label DataFrame."""
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif raw and isinstance(raw[0], dict):
        df = pd.DataFrame(raw)
    else:
        df = pd.DataFrame(list(raw), columns=["text", "label"])
    return df[["text", "label"]].reset_index(drop=True)


def load_tickets() -> pd.DataFrame:
    """Return the 1,200 generated messages, using make_tickets() defaults."""
    from tickets_data import make_tickets

    return _to_frame(make_tickets())


def split_data(
    df: pd.DataFrame, seed: int = SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split into train, validation and test rows."""
    df = df.reset_index(drop=True).copy()
    df["row_id"] = range(len(df))
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def sample_train(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified sample of n rows, drawn from the training rows only."""
    if n >= len(train):
        return train.sample(frac=1, random_state=seed).reset_index(drop=True)
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample.reset_index(drop=True)


def load_own_messages(path: Path = OWN_MESSAGES_PATH) -> pd.DataFrame:
    """The 40 hand-written messages, scored once at the end."""
    df = pd.read_csv(path)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {sorted(unknown)}")
    return df[["text", "label"]]


if __name__ == "__main__":
    data = load_tickets()
    print(data["label"].value_counts(), "\n")
    for label in LABELS:
        print(f"--- {label}")
        for text in data[data["label"] == label]["text"].head(12):
            print("  ", text)
    tr, va, te = split_data(data)
    print(f"\ntrain={len(tr)} val={len(va)} test={len(te)}")

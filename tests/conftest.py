"""Shared fixtures: a tiny offline DistilBERT so the suite runs in minutes."""

import pandas as pd
import pytest
from transformers import DistilBertConfig, DistilBertTokenizerFast

from finetune import ID2LABEL, LABEL2ID
from prepare import load_tickets, split_data

WORDS = (
    "my card was charged twice refund bill payment price the bike brake chain "
    "flat tyre seat broken dock station full empty no bikes app login password "
    "account email locked cannot sign in this happened again today hello help"
).split()


@pytest.fixture(scope="session")
def tickets() -> pd.DataFrame:
    return load_tickets()


@pytest.fixture(scope="session")
def splits(tickets):
    return split_data(tickets)


@pytest.fixture(scope="session")
def tiny_tokenizer():
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *dict.fromkeys(WORDS)]
    tokenizer = DistilBertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})
    assert tokenizer.tokenize("the bike") == ["the", "bike"]
    return tokenizer


@pytest.fixture
def tiny_config(tiny_tokenizer):
    return DistilBertConfig(
        vocab_size=tiny_tokenizer.vocab_size,
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        max_position_embeddings=128,
        num_labels=4,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

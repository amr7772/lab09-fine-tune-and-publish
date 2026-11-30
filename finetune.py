"""Fine-tune DistilBERT for four-way classification: head only, or the whole model."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from prepare import LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 64
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))
HEAD_PREFIXES = ("pre_classifier", "classifier")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer(name: str = MODEL_NAME):
    return AutoTokenizer.from_pretrained(name)


def build_model(mode: str, seed: int, name: str = MODEL_NAME, config=None):
    """Pretrained body + new head (seeded). mode='head' freezes the body."""
    if mode not in ("head", "full"):
        raise ValueError(f"mode must be 'head' or 'full', not {mode!r}")
    set_seed(seed)
    if config is not None:
        model = AutoModelForSequenceClassification.from_config(config)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
        )
    if mode == "head":
        for param_name, param in model.named_parameters():
            param.requires_grad = param_name.startswith(HEAD_PREFIXES)
    return model


def tokenize(tokenizer, texts, max_length: int = MAX_LENGTH) -> list[dict]:
    """Truncate to max_length; no padding here (the collator pads per batch)."""
    enc = tokenizer(list(texts), truncation=True, max_length=max_length)
    return [{k: enc[k][i] for k in enc} for i in range(len(texts))]


def _loader(tokenizer, texts, labels=None, batch_size=16, shuffle=False, seed=0):
    items = tokenize(tokenizer, texts)
    if labels is not None:
        for item, label in zip(items, labels, strict=True):
            item["labels"] = LABEL2ID[label]
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def predict_proba(model, tokenizer, texts, batch_size: int = 64) -> np.ndarray:
    model.to(DEVICE).eval()
    out = []
    with torch.no_grad():
        for batch in _loader(tokenizer, texts, batch_size=batch_size):
            logits = model(**batch.to(DEVICE)).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def predict(model, tokenizer, texts) -> list[str]:
    return [ID2LABEL[i] for i in predict_proba(model, tokenizer, texts).argmax(1)]


def train(
    model,
    tokenizer,
    train_texts,
    train_labels,
    val_texts=None,
    val_labels=None,
    lr: float = 5e-5,
    epochs: int = 4,
    batch_size: int = 16,
    seed: int = 0,
    log=print,
) -> list[dict]:
    """Plain training loop. Returns one row per epoch: loss and val accuracy."""
    set_seed(seed)
    model.to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    loader = _loader(
        tokenizer, train_texts, train_labels, batch_size, shuffle=True, seed=seed
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch["labels"])
            count += len(batch["labels"])
        row = {"epoch": epoch, "train_loss": total / count}
        if val_texts is not None:
            preds = predict(model, tokenizer, val_texts)
            row["val_accuracy"] = float(
                np.mean(np.array(preds) == np.array(val_labels))
            )
        history.append(row)
        log(
            f"  epoch {epoch}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
        )
    return history

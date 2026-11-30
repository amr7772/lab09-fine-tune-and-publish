"""Save the fine-tuned model and write its model card."""

from __future__ import annotations

import json
from pathlib import Path

from finetune import MODEL_NAME

CARD_HEADINGS = ["## Intended use", "## Training data", "## Results", "## Limitations"]


def save_model(model, tokenizer, path: Path = Path("model")) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def _results_table(final: dict) -> str:
    lines = [
        "| Method | Test accuracy | Test macro F1 | Own 40 messages accuracy |",
        "|---|---|---|---|",
    ]
    for method, row in final["test"].items():
        own = final.get("own_messages", {}).get(method, {}).get("accuracy")
        own_text = f"{own:.3f}" if own is not None else "n/a"
        lines.append(
            f"| {method} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | {own_text} |"
        )
    return "\n".join(lines)


def write_model_card(final: dict, path: Path = Path("model/README.md")) -> Path:
    """final is the content of reports/final.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    card = f"""---
license: apache-2.0
base_model: {MODEL_NAME}
pipeline_tag: text-classification
language: en
tags:
- text-classification
- distilbert
---

# Lakeshore Ticket Sorter (DistilBERT, {final["model_variant"]} fine-tuning)

Suggests a support queue (billing, bike_fault, station, account) for a short
customer message.

## Intended use

A course exercise (Humber AIGC 5005, Lab 09). It suggests a queue for a short
English support message so a person can confirm it. It is not meant to route real
customer messages without a human check.

## Training data

{final["train_rows"]} invented messages produced by `tickets_data.py`
(`make_tickets()` with default arguments), sampled with a stratified draw from a
fixed 60/20/20 split (seed {final["split_seed"]}). Settings were chosen on the
validation rows; the test rows were used once.

## Results

All methods were trained on the same {final["train_rows"]} rows and scored on the
same {final["test_rows"]} test rows.

{_results_table(final)}

## Limitations

The training text was invented by a generator that repeats a small set of
sentence patterns, so these scores are likely higher than on real customer
messages. About one message in eight says nothing about its topic and about one
in ten mixes two topics, so no model can be fully correct. English only.
"""
    path.write_text(card, encoding="utf-8")
    return path


if __name__ == "__main__":
    final = json.loads(Path("reports/final.json").read_text())
    print(write_model_card(final))

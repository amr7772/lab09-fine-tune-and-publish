"""Gradio demo. Runs locally from the Hub model ID (or a local folder).

MODEL=your-username/lakeshore-ticket-sorter python app.py
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

EMPTY_MESSAGE = "Please type a customer message first."


def make_classifier(model, tokenizer):
    model.eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    def classify(text: str) -> dict[str, float]:
        if text is None or not text.strip():
            raise ValueError(EMPTY_MESSAGE)
        enc = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)[0]
        return {label: float(p) for label, p in zip(labels, probs, strict=True)}

    return classify


def load_classifier(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    return make_classifier(model, tokenizer)


def build_demo(classify):
    import gradio as gr

    def ui(text):
        try:
            return classify(text)
        except ValueError as err:
            raise gr.Error(str(err)) from err

    return gr.Interface(
        fn=ui,
        inputs=gr.Textbox(lines=3, label="Customer message"),
        outputs=gr.Label(num_top_classes=4, label="Suggested queue"),
        title="Lakeshore Ticket Sorter",
        description="Scores the message for each of the four support queues.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    build_demo(load_classifier(os.environ.get("MODEL", "model"))).launch()

"""What runs on the Hugging Face Space. Loads the published model from the Hub."""

import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import spaces

    gpu = spaces.GPU
except ImportError:

    def gpu(function):
        return function


# Change this to your own model repository.
MODEL = os.environ.get("MODEL", "your-username/lakeshore-ticket-sorter")
EMPTY_MESSAGE = "Please type a customer message first."

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
LABELS = [model.config.id2label[i] for i in range(model.config.num_labels)]


@gpu
def classify(text):
    if text is None or not text.strip():
        raise gr.Error(EMPTY_MESSAGE)
    enc = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    return {label: float(p) for label, p in zip(LABELS, probs, strict=True)}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Customer message"),
    outputs=gr.Label(num_top_classes=4, label="Suggested queue"),
    title="Lakeshore Ticket Sorter",
    description="Scores the message for each of the four support queues.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()

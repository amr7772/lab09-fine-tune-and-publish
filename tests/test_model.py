import pytest
import torch

import finetune as ft
from finetune import build_model, predict, tokenize, train

TEXTS = [
    "my card was charged twice",
    "the bike brake is broken",
    "the dock station is full",
    "cannot sign in to my account",
]
LABELS = ["billing", "bike_fault", "station", "account"]


def _body(model):
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if not n.startswith(ft.HEAD_PREFIXES)
    }


def test_tokenization_truncates_and_keeps_labels(tiny_tokenizer):
    long_text = " ".join(["bike"] * 500)
    items = tokenize(tiny_tokenizer, [long_text, "hello"], max_length=16)
    assert len(items[0]["input_ids"]) == 16
    assert len(items[1]["input_ids"]) < 16  # no padding to the maximum
    loader = ft._loader(tiny_tokenizer, [long_text, "hello"], ["billing", "station"])
    batch = next(iter(loader))
    assert batch["labels"].tolist() == [0, 2]


def test_head_only_freezes_body(tiny_tokenizer, tiny_config):
    model = build_model("head", seed=0, config=tiny_config)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith(ft.HEAD_PREFIXES) for n in trainable)
    before = _body(model)
    head_before = model.classifier.weight.detach().cpu().clone()
    train(model, tiny_tokenizer, TEXTS, LABELS, lr=1e-2, epochs=2, log=lambda _: 0)
    after = _body(model)
    assert all(torch.equal(before[n], after[n]) for n in before)
    assert not torch.equal(head_before, model.classifier.weight.detach().cpu())


def test_full_finetune_changes_body_and_is_repeatable(tiny_tokenizer, tiny_config):
    runs = []
    for _ in range(2):
        model = build_model("full", seed=7, config=tiny_config)
        before = _body(model)
        hist = train(
            model,
            tiny_tokenizer,
            TEXTS,
            LABELS,
            lr=5e-3,
            epochs=2,
            seed=7,
            log=lambda _: 0,
        )
        after = _body(model)
        assert any(not torch.equal(before[n], after[n]) for n in before)
        runs.append(hist[-1]["train_loss"])
    assert runs[0] == pytest.approx(runs[1], rel=1e-5)


def test_can_memorize_a_tiny_batch(tiny_tokenizer, tiny_config):
    model = build_model("full", seed=0, config=tiny_config)
    hist = train(
        model,
        tiny_tokenizer,
        TEXTS,
        LABELS,
        lr=5e-3,
        epochs=40,
        batch_size=4,
        log=lambda _: 0,
    )
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert predict(model, tiny_tokenizer, TEXTS) == LABELS

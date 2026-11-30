import pytest

from app import EMPTY_MESSAGE, load_classifier
from finetune import build_model, predict
from share import CARD_HEADINGS, save_model, write_model_card

FINAL = {
    "model_variant": "full",
    "split_seed": 42,
    "train_rows": 600,
    "test_rows": 240,
    "test": {
        "tfidf_logreg": {"accuracy": 0.8, "macro_f1": 0.79},
        "distilbert_full": {"accuracy": 0.82, "macro_f1": 0.81},
    },
    "own_messages": {"tfidf_logreg": {"accuracy": 0.6}},
}
TEXTS = ["my card was charged twice", "the dock station is full"]


def test_saved_model_reloads_with_same_predictions_and_card(
    tmp_path, tiny_tokenizer, tiny_config
):
    model = build_model("full", seed=0, config=tiny_config)
    save_model(model, tiny_tokenizer, tmp_path)
    reloaded = build_model("full", seed=1, name=str(tmp_path))
    assert predict(model, tiny_tokenizer, TEXTS) == predict(
        reloaded, tiny_tokenizer, TEXTS
    )
    card = write_model_card(FINAL, tmp_path / "README.md").read_text()
    assert card.startswith("---\nlicense:")
    positions = [card.index(h) for h in CARD_HEADINGS]
    assert positions == sorted(positions)
    assert "tfidf_logreg" in card and "invented" in card


def test_app_scores_every_queue_and_rejects_empty(
    tmp_path, tiny_tokenizer, tiny_config
):
    save_model(
        build_model("full", seed=0, config=tiny_config), tiny_tokenizer, tmp_path
    )
    classify = load_classifier(str(tmp_path))
    scores = classify("the bike brake is broken")
    assert set(scores) == {"billing", "bike_fault", "station", "account"}
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    for empty in ["", "   ", None]:
        with pytest.raises(ValueError, match=EMPTY_MESSAGE):
            classify(empty)

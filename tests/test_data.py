import pytest

from baselines import fit_baseline
from evaluate import score
from prepare import LABELS, sample_train, split_data


@pytest.mark.parametrize("seed", [0, 1, 42, 123])
def test_split_sizes_and_no_overlap(tickets, seed):
    train, val, test = split_data(tickets, seed=seed)
    n = len(tickets)
    assert len(train) == int(n * 0.6)
    assert len(val) == len(test) == int(n * 0.2)
    ids = [set(part["row_id"]) for part in (train, val, test)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert len(ids[0] | ids[1] | ids[2]) == n


def test_sample_train_size_labels_and_source(splits):
    train, _, _ = splits
    sample = sample_train(train, 100, seed=3)
    assert len(sample) == 100
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["row_id"]) <= set(train["row_id"])
    assert sample_train(train, 100, seed=3).equals(sample)


def test_tfidf_beats_most_common(splits):
    train, val, _ = splits
    sample = sample_train(train, 300, seed=0)
    scores = {
        name: score(
            val["label"],
            fit_baseline(name, sample["text"], sample["label"]).predict(val["text"]),
        )
        for name in ("most_common", "tfidf_logreg")
    }
    assert scores["tfidf_logreg"]["accuracy"] > scores["most_common"]["accuracy"]

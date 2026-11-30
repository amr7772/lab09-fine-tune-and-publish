"""Run the whole comparison and write everything in reports/.

python run_experiments.py            # full grid (CPU: roughly 30-60 minutes)
python run_experiments.py --quick    # tiny smoke run to check the code
python run_experiments.py --own-only # score data/own_messages.csv with the saved model
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

import finetune as ft
from baselines import BASELINES, fit_baseline
from evaluate import save_confusion_matrix, save_learning_curve, score, summarize
from prepare import (
    OWN_MESSAGES_PATH,
    SPLIT_SEED,
    load_own_messages,
    load_tickets,
    sample_train,
    split_data,
)
from share import save_model, write_model_card

REPORTS = Path("reports")
CANDIDATES = Path(".candidates")
SIZES = [100, 300, 600]
SEEDS = [0, 1, 2]
VARIANTS = ["head", "full"]
# Learning rates tried on the validation rows (size 300, seed 0) per variant.
LR_GRID = {"head": [5e-4, 2e-3], "full": [3e-5, 5e-5]}
EPOCHS = {"head": 8, "full": 4}


def tune(train, val, tokenizer, size: int, log) -> dict:
    """Pick the learning rate for each variant on validation rows only."""
    rows = []
    sample = sample_train(train, size, seed=0)
    for variant in VARIANTS:
        for lr in LR_GRID[variant]:
            log(f"[tune] {variant} lr={lr}")
            model = ft.build_model(variant, seed=0)
            hist = ft.train(
                model,
                tokenizer,
                sample["text"],
                sample["label"],
                val["text"],
                val["label"],
                lr=lr,
                epochs=EPOCHS[variant],
                seed=0,
                log=log,
            )
            rows.append(
                {
                    "variant": variant,
                    "lr": lr,
                    "epochs": EPOCHS[variant],
                    "size": size,
                    "val_accuracy": hist[-1]["val_accuracy"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "tuning.csv", index=False)
    best = table.loc[table.groupby("variant")["val_accuracy"].idxmax()]
    return {r.variant: {"lr": r.lr, "epochs": int(r.epochs)} for r in best.itertuples()}


def score_own_only() -> None:
    """Score the 40 hand-written messages once, with the already saved choices."""
    final = json.loads((REPORTS / "final.json").read_text())
    train, _, _ = split_data(load_tickets(), seed=SPLIT_SEED)
    sample = sample_train(train, final["train_rows"], seed=0)
    own = load_own_messages()
    for name in BASELINES:
        model = fit_baseline(name, sample["text"], sample["label"], 0)
        final["own_messages"][name] = score(own["label"], model.predict(own["text"]))
    tuned = ft.build_model(final["model_variant"], 0, name="model")
    tok = ft.load_tokenizer("model")
    name = f"distilbert_{final['model_variant']}"
    final["own_messages"][name] = score(
        own["label"], ft.predict(tuned, tok, own["text"])
    )
    (REPORTS / "final.json").write_text(json.dumps(final, indent=2))
    write_model_card(final, Path("model") / "README.md")
    print(json.dumps(final["own_messages"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--own-only", action="store_true")
    args = parser.parse_args()
    if args.own_only:
        score_own_only()
        return
    sizes, seeds = (SIZES, SEEDS) if not args.quick else ([40, 80], [0])
    REPORTS.mkdir(exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        log_lines.append(msg)

    train, val, test = split_data(load_tickets(), seed=SPLIT_SEED)
    log(f"split: train={len(train)} val={len(val)} test={len(test)}")
    tokenizer = ft.load_tokenizer()

    if args.quick:
        settings = {v: {"lr": LR_GRID[v][-1], "epochs": 1} for v in VARIANTS}
    else:
        settings = tune(train, val, tokenizer, size=300, log=log)
    log(f"settings chosen on validation: {settings}")

    results, epoch_rows = [], []
    largest = max(sizes)
    for size in sizes:
        for seed in seeds:
            sample = sample_train(train, size, seed)
            for name in BASELINES:
                model = fit_baseline(name, sample["text"], sample["label"], seed)
                s = score(val["label"], model.predict(val["text"]))
                results.append(
                    {
                        "method": name,
                        "size": size,
                        "seed": seed,
                        "val_accuracy": s["accuracy"],
                        "val_macro_f1": s["macro_f1"],
                    }
                )
            for variant in VARIANTS:
                cfg = settings[variant]
                log(f"[run] distilbert_{variant} size={size} seed={seed} {cfg}")
                model = ft.build_model(variant, seed)
                hist = ft.train(
                    model,
                    tokenizer,
                    sample["text"],
                    sample["label"],
                    val["text"],
                    val["label"],
                    lr=cfg["lr"],
                    epochs=cfg["epochs"],
                    seed=seed,
                    log=log,
                )
                for h in hist:
                    epoch_rows.append(
                        {
                            "method": f"distilbert_{variant}",
                            "size": size,
                            "seed": seed,
                            **h,
                        }
                    )
                s = score(val["label"], ft.predict(model, tokenizer, val["text"]))
                results.append(
                    {
                        "method": f"distilbert_{variant}",
                        "size": size,
                        "seed": seed,
                        "val_accuracy": s["accuracy"],
                        "val_macro_f1": s["macro_f1"],
                        "lr": cfg["lr"],
                        "epochs": cfg["epochs"],
                    }
                )
                if size == largest and seed == 0:
                    save_model(model, tokenizer, CANDIDATES / variant)

    results = pd.DataFrame(results)
    results.to_csv(REPORTS / "results.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(REPORTS / "training_log.csv", index=False)
    save_learning_curve(results, REPORTS / "learning_curve.png")
    summary = summarize(results)
    summary.to_csv(REPORTS / "summary.csv", index=False)
    log("\n" + summary.to_string(index=False))

    # Final choice on validation only, at the largest size.
    at_largest = summary[summary["size"] == largest].set_index("method")["mean"]
    chosen = at_largest.idxmax()
    ft_means = at_largest[[f"distilbert_{v}" for v in VARIANTS]]
    best_variant = ft_means.idxmax().removeprefix("distilbert_")
    log(f"chosen on validation: {chosen}; best fine-tuned: {best_variant}")

    # Test rows and own messages: scored once, here.
    final_sample = sample_train(train, largest, seed=0)
    tuned_model = ft.build_model(best_variant, 0, name=str(CANDIDATES / best_variant))
    tuned_tok = ft.load_tokenizer(str(CANDIDATES / best_variant))
    predictors = {
        name: fit_baseline(name, final_sample["text"], final_sample["label"], 0).predict
        for name in BASELINES
    }
    predictors[f"distilbert_{best_variant}"] = lambda texts: ft.predict(
        tuned_model, tuned_tok, texts
    )

    final = {
        "chosen_method": chosen,
        "model_variant": best_variant,
        "settings": settings,
        "split_seed": SPLIT_SEED,
        "train_rows": largest,
        "test_rows": len(test),
        "test": {},
        "own_messages": {},
    }
    for name, fn in predictors.items():
        preds = fn(test["text"])
        final["test"][name] = score(test["label"], preds)
        if name == chosen:
            save_confusion_matrix(
                test["label"],
                preds,
                REPORTS / "confusion_matrix.png",
                f"{name} on the test rows",
            )
    if OWN_MESSAGES_PATH.exists():
        own = load_own_messages()
        for name, fn in predictors.items():
            final["own_messages"][name] = score(own["label"], fn(own["text"]))
    else:
        log(f"WARNING: {OWN_MESSAGES_PATH} not found; own messages not scored")

    (REPORTS / "final.json").write_text(json.dumps(final, indent=2))
    (REPORTS / "run_log.txt").write_text("\n".join(log_lines))
    model_dir = Path("model")
    if model_dir.exists():
        shutil.rmtree(model_dir)
    shutil.copytree(CANDIDATES / best_variant, model_dir)
    write_model_card(final, model_dir / "README.md")
    log(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()

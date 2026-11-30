# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: <https://huggingface.co/amreleraqi09/lakeshore-ticket-sorter>
Space: none, fallback used. My free Hugging Face account already uses its two
ZeroGPU Spaces for earlier labs, and Gradio on CPU now needs a paid plan, so the
demo is a screen recording of `app.py` running from the Hub model (`reports/demo.mp4`).

## What it does

Lakeshore Bike Share sorts support messages by hand into four queues: billing,
bike_fault, station and account. This project checks whether a fine-tuned
DistilBERT model suggests the queue better than two cheap baselines, when all of
them learn from the same few hundred labelled messages. It also publishes the
model and a small Gradio app that scores a message for every queue.

## How to run it

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python prepare.py                     # label counts, sample messages, split sizes
python run_experiments.py             # recreates reports/ and model/
python run_experiments.py --own-only  # scores data/own_messages.csv once
python -m ruff format --check .
python -m ruff check .
python -m pytest
MODEL=amreleraqi09/lakeshore-ticket-sorter python app.py
```

In PowerShell set the model with `$env:MODEL = "amreleraqi09/lakeshore-ticket-sorter"`,
then run `python app.py` and open the local address it prints.

The first run downloads the base model, so it needs internet. On a laptop CPU the
full grid takes roughly 30 to 60 minutes; I ran it on a Colab T4 GPU, where it took
about 5 minutes. The code picks the GPU when there is one. `model/` (about 270 MB)
is in `.gitignore`; `python run_experiments.py` recreates it.

## Data and split

`tickets_data.py` is the given file, committed first and unchanged.
`make_tickets()` runs with its default arguments and returns 1,200 messages. The
labels are not balanced: bike_fault is the largest queue, so always guessing it
gives about 29%.

One stratified 60/20/20 split with seed 42 is made before anything is fitted:
720 training, 240 validation and 240 test rows, with no overlap (checked in the
tests). Training samples of 100, 300 and 600 rows are stratified draws from the
training part only, with seeds 0, 1 and 2. The test rows were used once, after
every choice had been made on the validation rows.

## Methods

- **Most common label**: predicts the largest queue in the sample.
- **TF-IDF + logistic regression**: word unigrams and bigrams, sublinear TF, C = 10.
- **DistilBERT, head only**: `distilbert/distilbert-base-uncased` with the body
  frozen; only the new classification head is trained.
- **DistilBERT, full**: the same model with every weight trained.

Both DistilBERT variants use my own training loop with AdamW, batch size 16,
truncation at 64 tokens and padding per batch with a data collator. Training loss
and validation accuracy are logged every epoch (`reports/training_log.csv`).

I chose the learning rate for each variant on the validation rows only, at 300
examples with seed 0 (`reports/tuning.csv`):

| Variant | Learning rates tried | Epochs | Validation accuracy | Chosen |
|---|---|---|---|---|
| Head only | 5e-4 / 2e-3 | 8 | 0.796 / 0.829 | 2e-3 |
| Full | 3e-5 / 5e-5 | 4 | 0.904 / 0.908 | 5e-5 |

Every method was trained on exactly the same sampled rows and scored on the same
validation rows.

## Results

Validation accuracy, mean over three seeds with the range in brackets
(`reports/summary.csv`, every run in `reports/results.csv`):

| Training examples | Most common | TF-IDF + LR | DistilBERT head | DistilBERT full |
|---|---|---|---|---|
| 100 | 0.288 | 0.771 (0.733-0.808) | 0.760 (0.742-0.771) | 0.844 (0.825-0.858) |
| 300 | 0.288 | 0.844 (0.817-0.883) | 0.779 (0.746-0.829) | 0.910 (0.900-0.921) |
| 600 | 0.288 | 0.840 (0.833-0.846) | 0.821 (0.804-0.846) | 0.904 (0.896-0.913) |

![Learning curve](reports/learning_curve.png)

Full fine-tuning had the best validation mean at 600 examples, so it is the final
method. Scored once on the 240 test rows (`reports/final.json`), with every method
trained on the same 600 rows:

| Method | Test accuracy | Test macro F1 |
|---|---|---|
| Most common | 0.292 | 0.113 |
| TF-IDF + LR | 0.867 | 0.863 |
| DistilBERT full | 0.908 | 0.910 |

The test result matches validation: full fine-tuning is about four to six points
above TF-IDF, and the gap is larger than the spread between seeds.

![Confusion matrix of DistilBERT full on the test rows](reports/confusion_matrix.png)

## Your own 40 messages

`data/own_messages.csv` holds 40 messages I wrote myself, ten per queue, never used
for training or for choosing settings. I scored them once, with the same three
models that were scored on the test rows (`python run_experiments.py --own-only`):

| Method | Own 40 accuracy | Own 40 macro F1 | Test accuracy |
|---|---|---|---|
| Most common | 0.250 | 0.100 | 0.292 |
| TF-IDF + LR | 0.850 | 0.850 | 0.867 |
| DistilBERT full | 0.925 | 0.924 | 0.908 |

The fine-tuned model got 37 of 40 right. Its three mistakes: a returned bike that
the app still shows as on a trip (station, predicted bike_fault), and two account
messages about adding a credit card and missing ride receipts (predicted billing).
Those two use money words, so I can see why the model chose billing. With only 40
messages, one mistake moves accuracy by 2.5 points, so these numbers are rough.

## Publishing

`run_experiments.py` saves the final model to `model/` and writes its model card
(`share.py`). The model and the card are on the Hub at
<https://huggingface.co/amreleraqi09/lakeshore-ticket-sorter>. To publish again,
sign in once with `hf auth login` and run
`python publish.py --model amreleraqi09/lakeshore-ticket-sorter`. No token is
stored anywhere in this repository.

Fallback for the Space: `space/` holds the files a Space would need, but no Space
was created (see the line at the top). `app.py` loads the model from the Hub ID
above, and `reports/demo.mp4` shows it scoring one message for each queue and
refusing an empty text box.

## Tests

`python -m pytest` runs 9 test functions (12 cases, because one is parametrized
over four seeds). They cover the split sizes and overlap, the small-sample
function, TF-IDF beating the most common label, truncation, the frozen body in
head-only training, full fine-tuning changing the body and repeating with the same
seed, memorizing a tiny batch, saving and reloading the model with the same
predictions, the model card headings, and the app's scores and empty-text error.
They use a tiny DistilBERT built in the tests, so they need no download and
finish in seconds.

## Limitations

The messages are invented and repeat a small set of sentence patterns, so all of
these scores are likely higher than they would be on real customer messages. About
one message in eight says nothing about its topic, so no method can reach 100%.
The test set has only 240 rows, so a difference of one or two points is within
noise. Three seeds give a rough range, not a confidence interval.

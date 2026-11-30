# Report: should we fine-tune a model to sort support messages?

## The result in one sentence

With 600 labelled messages, the fully fine-tuned DistilBERT model scored 0.904 on
the validation rows (range 0.896 to 0.913 over three seeds) and 0.908 on the test
rows, against 0.840 (0.833 to 0.846) and 0.867 for the best cheap baseline,
TF-IDF with logistic regression.

## Where fine-tuning helped and where it did not

Fine-tuning the whole model helped at every size I tried. At 100 examples it was
already at 0.844, about seven points above TF-IDF, and at 300 and 600 the gap stayed
around six points with no overlap between the seed ranges. Training only the new
head did not help. It stayed below TF-IDF at every size (0.821 at 600), so the
cheap option beats the half-way option here. The learning curve also shows that
full fine-tuning stopped improving after 300 examples (0.910 at 300, 0.904 at 600).

## Why I think so

I see two reasons. First, the frozen DistilBERT body was not trained to separate
these four queues, so a small head on top of it cannot do much better than counting
words, while full fine-tuning lets the model learn which phrases matter. Second,
the generated messages repeat a small set of sentence patterns, which keeps
TF-IDF strong and makes the whole task easier than real mail. I checked the first
reason by comparing head-only and full training on the same rows and settings. I
checked the second with my own messages below. Seed noise is a third possible
reason for small gaps, but the ranges do not overlap, so it does not explain the
main result.

## What my own 40 messages showed

On 40 messages I wrote myself, the fine-tuned model got 37 right (0.925) and
TF-IDF got 34 (0.85). Both are close to their test scores, so the generated data
does not seem to flatter the models much on short, clear complaints. Two of the
model's three mistakes mix topics: a card problem I filed under account was read
as billing, and so was a request for missing receipts.

## Recommendation

I would use the fine-tuned model to suggest a queue, with a person confirming it,
because it is about five points more accurate than TF-IDF and it held up on my own
messages. One thing would change my mind: if it scores no better than TF-IDF on a
few hundred real, labelled customer messages, the simpler model is cheaper to run
and easier to explain.

## What this evidence cannot tell you

All training and test messages were invented. I cannot say how either model
handles real customers, other languages or long emails. The test set has only 240
rows and my own set only 40, so differences of one or two points are within noise.

# Project Slim

How much spelling can a model learn from first names alone? Project Slim trains one randomly initialized Transformer to predict the next character of a name. The whole pipeline fits in two Python files.

## See the saved model in action

Open the repository directory. On Linux with Python 3.12, set up CPU PyTorch and draw eight names from the included checkpoint:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python train.py --sample
```

The first three draws are `madyaa`, `baraley`, and `aviana`. Sampling uses a fixed seed.

## Reproduce training from scratch

In the same environment, run:

```sh
python fetch.py
python train.py
python train.py --sample
```

The first command rebuilds the included split from the public source. The second starts with random weights and replaces slim.pt and results.json. The third reloads the new checkpoint. The recorded run used Python 3.12.14. For offline training after setup, use the included split and skip the fetch.

## Follow one example

![One training step with ada: shift the target by one character, embed letters and positions, apply causal attention, score the next letters, and update weights with AdamW. Validation only scores predictions.](docs/project-slim-training.png)

1. **Fetch and split.** fetch.py downloads the [SSA national ZIP](https://www.ssa.gov/OACT/babynames/limits.html) and reads only yob2024.txt. It checks the SHA-256 of that member so a future revision cannot silently change the experiment. It keeps the first column, trims whitespace, lowercases, and deduplicates across all rows. Sex and occurrence counts are discarded. It sorts the names before shuffling with seed 2024. The nearest whole number to 10% goes to the holdout. Each spelling belongs to exactly one split.
2. **Make a prediction problem.** For anna, the input is `.anna` and the target is `anna.`. The dot marks a name boundary. There are 27 symbols, each represented by its index in a fixed alphabet. Shorter sequences have trailing padding. Padded targets contribute no loss.
3. **Train.** Character and position embeddings feed one Transformer block with four attention heads, width 48 and a 96-unit feed-forward layer. A triangular mask hides future characters. A linear layer scores all 27 options. AdamW updates the weights from the average next-character cross-entropy. The job uses one CPU thread and stops after 1,000 batches of 64 names sampled uniformly with replacement.
4. **Evaluate.** With the final weights fixed, train.py scores every target character, including each end marker, across each split. Loss is the mean negative log probability in natural-log units per target. Lower is better. Uniform guessing gives about 3.296.
5. **Generate.** Starting from a dot, draw a character in proportion to its predicted probability, append it, then repeat until a dot or the 16-character cap. The eight draws below use seed 27 with no filtering.

## What the experiment measures

Held-out loss measures how well next-character predictions transfer to unseen spellings from this one collection. Samples can coincide with training names. Each spelling receives equal sampling weight, so generated frequencies do not estimate baby-name popularity. This experiment provides no evidence about conversation, factual knowledge, or performance on ordinary prose.

## Included checkpoint (1,000 training steps)

26,396 training names and 2,933 held-out names. 22,347 trainable parameters. The optimizer loop took 6.96 seconds of wall time, excluding setup and final evaluation.

| Final loss | Nats per character |
|---|---:|
| Training | 2.1485 |
| Held-out | 2.1718 |

Samples in draw order — madyaa, baraley, aviana, rovert, jaelila, makirah, emroit, cogir.

## Compare with a model that remembers one character

Run `python bigram.py` to try the included [bigram baseline](bigram.py). For a prefix like `ann`, the bigram predicts the next character using only the final `n`. It counts adjacent symbols in the training split and adds one to each possible pair before converting counts to probabilities. Both models score the same 20,867 held-out targets, including the first letter and final dot of every name, with padding ignored. On this split the bigram scored **2.4789** nats per target and the Transformer scored **2.1718**. The Transformer assigned higher probability to the observed next characters on average.

## Does adding older names help?

In a separate scratch experiment, both Transformers trained for 6,000 steps with the same architecture, initialization seed, optimizer, and batch size. The expanded training set added 14,063 unique spellings from 2020–2023 after excluding every name already in the 2024 split. Both training sets had zero overlap with the 2,933 validation names.

A stronger count baseline used up to four previous characters. For example, after `anna` it counts what followed `anna`, smoothing that estimate with counts for `nna`, `na`, `a`, and the overall character frequencies. Shorter contexts contribute more when a longer context has few observations. The count model was fit separately to each training set.

| Training names | Transformer validation loss at 6,000 steps | Smoothed n-gram validation loss |
|---|---:|---:|
| 26,396 from 2024 | 2.10603 | 2.08745 |
| 40,459 with the 2020–2023 additions | 2.09540 | 2.03346 |

All four scores use the same 20,867 next-character targets, including name endings. Lower is better. Adding older names improved both models on this split, and the n-gram scored best in both comparisons. The extra years changed the mix of spellings as well as the number of names. These results cover one seed on a repeatedly consulted development validation set. Performance on a fresh test set remains unmeasured.

The 6,000-step checkpoints and four-character-context comparator were scratch artifacts. The runnable examples in this repository use the 1,000-step checkpoint and the one-character bigram. Russ directed the experiments, and Codex assisted with implementation and runs.

## Try one change

How much does the model learn in its first 100 updates? In a spare checkout, change `STEPS = 1000` to `STEPS = 100` in train.py. Keep the included data files and seeds as they are. Run `python train.py` and compare its held-out loss with 2.1718. Then run `python train.py --sample` and compare the eight draws above. Using the same sampling seed makes differences easier to spot.

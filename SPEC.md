# Experiment 2: Can the Transformer beat a good n-gram?

This is the plan for the next Project Slim experiment. I'm writing it down before any of the code exists. Once I've filled in my predictions below, I'll tag this commit `spec-exp2-v1`, and that tag is the line in the sand. If I change anything after that, it goes in the Amendments section at the bottom with the date and the reason. I won't quietly edit the plan once results start coming in.

I'm using an agent to write the implementation. I'm saying so up front because it changes what this repo can prove. The code is not evidence of my skill. The plan, the predictions, the tests that catch bugs, and the record of what I rejected are.

## The question

The README already has one awkward result. At 6,000 training steps, a smoothed count model that looks back four characters beat my 22,347-parameter Transformer, on both the 2024-only data and the expanded data. That result came from one seed, scratch code I didn't keep, and a validation set I'd already looked at many times. So I don't fully trust it either way.

What I want to know is simple. On this dataset, is there any training budget or data size where the Transformer beats a well-smoothed n-gram on next-character loss? And does the answer still hold on names the models have never seen and I have never looked at?

## My predictions

I'm filling this in before the tag. The point is to be checkably right or wrong, so I'm committing to an answer on each one instead of hedging.

| # | Question | My prediction | Why I think so |
|---|---|---|---|
| P1 | Best n-gram order on the 2024-only data | | |
| P2 | Transformer vs. n-gram at 6,000 steps, 2024-only data (win, lose, or too close to call) | | |
| P3 | The same comparison on the expanded data | | |
| P4 | Does the extra data help the Transformer or the n-gram more? | | |
| P5 | How big the gap between validation and test loss will be, and which way it goes | | |
| P6 | How many steps the Transformer needs to beat the one-character bigram (2.4789) | | |

Some numbers worth keeping in mind. The 2024 training set has 187,129 next-character targets. There are 27 symbols. Names are short, so most of the useful information is close by. A four-character history has about 531,000 possible combinations, which is nearly three times the number of targets I have. Most long histories will be seen once or never.

## Data

I'll use four sets.

The **2024 training set** is the existing `data/train.txt`: 26,396 names, already pinned by hash.

The **expanded training set** is the 2024 names plus every unique spelling from 2020 through 2023. Any name that appears in validation or test is removed from it. Last time this came to 40,459 names. `fetch.py --expanded` will build it, and its hash gets pinned too.

The **validation set** is the existing `data/heldout.txt`: 2,933 names and 20,867 targets. I've already used it to make decisions, so I treat it as a development set, not as a fair final score.

The **test set** is new: spellings in `yob2025.txt` that don't appear anywhere in 2020 through 2024. I keep it sealed. The first time I download the 2025 file, I record its SHA-256. Test scores only come from `evaluate_test.py`. That script refuses to run unless the git tree is clean and the `spec-exp2-v1` tag exists, and it refuses to run a second time. Whatever it prints the one time it runs gets committed as is.

One caveat I know in advance. Names that are brand new in 2025 are rarer and stranger than a typical name. So the test set measures how well the models handle new spellings, not a fresh copy of the validation set. I expect test loss to be higher, and that alone wouldn't mean anything is broken.

If SSA hasn't published the 2025 file, there is no sealed test. I'll report validation results only and say so in the headline.

## Models and runs

The **Transformer** stays exactly as it is in `train.py`: same architecture, optimizer, learning rate, and batch size. I'm not tuning anything. I'll train it for 100, 1,000, and 6,000 steps, with seeds 0, 1, and 2, on both training sets. That's 18 runs, each on one CPU thread.

The **n-gram** uses interpolated Witten–Bell smoothing at orders 1 through 5, which means up to four previous characters of context. It backs off to single-letter frequencies and then to an even spread over all 27 symbols. Witten–Bell has nothing to tune and no randomness, so it doesn't need seeds. I fit it separately on each training set and pick the order on validation, but I report order 5 no matter what.

Two old numbers have to keep reproducing. The add-one bigram on the 2024 data scores **2.4789** on validation. The original Transformer (1,000 steps, seed 2024) scores **2.1718**. If either changes, something broke.

## How I'll decide who won

The score is average negative log-likelihood in nats per target. It counts every character, including the end-of-name dot, and skips padding. Guessing uniformly gives ln 27, or **3.2958**.

I compare the models name by name. For each validation or test name, I take the n-gram's total loss minus the Transformer's, using the Transformer's loss averaged over its three seeds. Then I bootstrap a 95% confidence interval over names, with 10,000 resamples and a fixed seed.

I'm setting the rules now so I can't bend them later.

- The **Transformer wins** a condition only if the interval is entirely above zero *and* all three seeds beat the n-gram on their own.
- The **n-gram wins** only if the interval is entirely below zero *and* all three seeds lose on their own.
- Anything else is **too close to call**, and I'll report it that way. I won't add more seeds after seeing the results just to break a tie.

The results go in one table. Each row is a training set and step count. The columns are the Transformer's mean and spread across seeds, the best n-gram, the interval, and the verdict. Under the table, each of my six predictions gets one line saying whether I was right. The ones I got wrong get the same space as the ones I got right.

## Tests that must catch real bugs

I'll write these before the implementation. A test only counts if I've seen it fail. For each one I'll deliberately break the code, watch the test go red, and record that in `tests/MUTATIONS.md`.

| ID | What it protects against | The check | The bug that should make it fail |
|---|---|---|---|
| F1 | The model seeing future characters | No reported loss is below 1.0, and the run stops if one is | Remove the causal mask (when I tried this, validation loss dropped to about 0.001) |
| F2 | Names leaking between sets | All four sets share no spellings | Copy one validation name into the expanded training set |
| F3 | Padding counted as targets | Validation has exactly 20,867 scored targets | Stop ignoring the padding label |
| F4 | Targets shifted wrong | Each target equals the next input character | Shift targets by zero or two positions |
| F5 | N-gram probabilities that don't add up | For 1,000 random contexts, all 27 probabilities are positive and sum to 1 | Drop the backoff weight |
| F6 | A broken scorer | A uniform model scores 3.2958 on validation | Average over padded positions too |
| F7 | Hidden randomness | Same seed and step count give the identical loss twice | Leave batch sampling unseeded |
| F8 | Quiet regressions | 2.4789 and 2.1718 still reproduce to four decimals | Change the architecture or the scorer |
| F9 | Learning something other than spelling | Trained on names with their letters shuffled, the model can't beat the bigram on validation | Shuffle only the evaluation data |
| F10 | Data changing under me | Every data file matches `data/HASHES` | Edit a single name |
| F11 | Peeking at the test set | `evaluate_test.py` refuses to run on a dirty tree, without the tag, or if results already exist | Delete the guard |

## Review log

`REVIEW_LOG.md` is where I record every piece of agent work I reject or fix, one line each: the date, the file, what the agent did, why it was wrong, and what I asked for instead.

I'll be watching especially for leakage, the metric quietly changing meaning, hyperparameters drifting, tests weakened until they pass, and write-ups that claim more than the numbers show. If the log is empty at the end, that isn't a clean bill of health. It means I didn't write things down.

## Order of work

1. This spec with my predictions filled in, plus the tests (still failing or skipped) and `data/HASHES`. Commit, then tag `spec-exp2-v1`.
2. The implementation: `ngram.py`, new flags on `train.py` (`--seed`, `--steps`, `--train-set`), `run_grid.py`, and `evaluate_test.py`.
3. `tests/MUTATIONS.md`, showing each test failing on its bug and then passing.
4. `results/val.json`, the README table, and the prediction scorecard.
5. One run of `evaluate_test.py`, with `results/test.json` committed untouched.
6. The finished `REVIEW_LOG.md`.

All of this runs on a laptop CPU in minutes. No GPU needed.

## Amendments

| Date | Section | What changed | Why | Before or after seeing results? |
|---|---|---|---|---|
| | | | | |

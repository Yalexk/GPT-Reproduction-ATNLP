# GPT-2 on BabyLM: ATNLP 2026/27, Assignment 2

A GPT-2 (pre-LN) trained from scratch on BabyLM-2026-Strict-Small (10M words) with our own byte-level BPE
tokenizer, then evaluated on training/validation loss (Experiment 1) and BLiMP (Experiment 2).

## Setup

Python 3.11+. Run all commands from this folder (the folder containing this README), the scripts find
each other's files through paths relative to themselves.

```bash
pip install -r requirements.txt
```

You need internet access: BabyLM is downloaded from the Hugging Face hub
(`BabyLM-community/BabyLM-2026-Strict-Small`) and BLiMP from GitHub (`alexwarstadt/blimp`, commit `3e56b06f`).
Both are cached after the first run. All scripts use CUDA, Apple MPS or the CPU, whichever is available.

## Quick check (no training)

Our results are already in `Task3/results/` (see [Results](#results)). The trained tokenizer and models are
included, so the results can be reproduced directly:

```bash
python Task3/plot_loss.py     # Experiment 1: loss curves from Task3/loss_history.json (a few seconds)
python Task3/blimp_eval.py    # Experiment 2: BLiMP with the epoch-1 and epoch-10 models (~1.5 min on an Apple M4 GPU)
```

## Full pipeline

| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `python Task1/sanity_checks.py` | The boilerplate's two tests on our model: output shape `(4, 80, 200)`; copy task reaches 100% validation token accuracy by epoch 5 (~10 s) | printed log |
| 2 | `python Task2/split.py` | *Optional.* Draws the 95/5 train/validation split of the text again (the same one, unless you change the seed) | `Task2/split.json` |
| 3 | `python Task2/train_tokenizer.py` | Trains the byte-level BPE tokenizer on the training text only (~17 min) | `Task3/bpe_merges.json` |
| 4 | `python Task3/pretrain.py` | Pretrains for 10 epochs (about 70 min in our run) | `Task3/gpt2_babylm_{epoch1,best,final}.pt`, `Task3/loss_history.json` |
| 5 | `python Task3/plot_loss.py` | Experiment 1: training and validation loss curves | `Task3/results/loss_epoch1.png`, `loss_full.png` |
| 6 | `python Task3/blimp_eval.py` | Experiment 2: BLiMP accuracy per linguistic term (downloads BLiMP the first time) | `Task3/results/blimp_*` |

Steps 3 and 4 overwrite the included tokenizer and models. If you change the split (step 2), redo steps 3–6.

## Files

Code:

| File | Contents |
|---|---|
| `Task1/transformer.py` | The model: `MultiHeadAttention`, `TransformerBlock`, `initialize_gpt2_weights`, `GPT2` |
| `Task1/sanity_checks.py` | The boilerplate notebook's two tests on our model |
| `Task2/split.py` | The train/validation split: rows kept in document order, cut into pieces of 1,000 rows, a random 5% of pieces (seed 42) held out. Done on the text, so the tokenizer never sees validation text |
| `Task2/bpe.py` | Our byte-level BPE tokenizer: GPT-2 pre-tokenization regex, 256 bytes + 7,743 merges + `<\|eos\|>` = 8,000 ids |
| `Task2/train_tokenizer.py` | Trains `bpe.py` on the training text and saves the merges |
| `Task2/dataloader.py` | Joins the rows with newlines into one token stream per split and cuts it into consecutive 256-token blocks (targets shifted by one). No text is truncated or padded: long rows continue in the next block |
| `Task3/pretrain.py` | Training loop with the assignment's hyperparameters; validation every 500 steps |
| `Task3/plot_loss.py` | Draws the loss curves for the first epoch and for all 10 epochs |
| `Task3/blimp_eval.py` | Scores each sentence as the sum of its token log-probabilities, with a newline token as context so the first word is scored too. A pair is correct if the good sentence scores strictly higher. Accuracy is averaged per term, then over the 13 terms. Interrupted runs resume from `Task3/blimp_cache/` |

Trained files and data (all produced by the steps above):

| File | Contents | Made by |
|---|---|---|
| `Task2/split.json` | Which 55 of the 1,105 pieces of 1,000 rows are held out for validation | step 2 |
| `Task3/bpe_merges.json` | The trained tokenizer: its 7,743 merges, in order | step 3 |
| `Task3/gpt2_babylm_epoch1.pt` | Model weights after 1 epoch (BLiMP "epoch 1") | step 4 |
| `Task3/gpt2_babylm_final.pt` | Model weights after 10 epochs (BLiMP "epoch 10") | step 4 |
| `Task3/gpt2_babylm_best.pt` | Model weights with the lowest validation loss; in our run that is the last step, so the same weights as `gpt2_babylm_final.pt` | step 4 |
| `Task3/loss_history.json` | Training loss at every step, validation loss every 500 steps | step 4 |
| `Task3/results/` | Our results for both experiments (listed under [Results](#results)) | steps 5–6 |

Hyperparameters (fixed by the assignment): embedding 512, 4 layers, 8 heads, context 256, dropout 0.1,
vocabulary 8,000, Adam with learning rate 3e-4, batch 32, gradient clipping 1.0, seed 42, 5% validation.

## Results

| | Ours | Assignment reference |
|---|---|---|
| Validation loss, 1 epoch (step 2,000) | 3.497 | 3.598 |
| Validation loss, 10 epochs | 2.841 | 2.857 |
| BLiMP, 1 epoch (mean of the 13 terms) | 60.53% | 58.7% |
| BLiMP, 10 epochs (mean of the 13 terms) | 68.99% | 68.2% |

Loss is cross-entropy in nats. Over all 67,000 pairs instead of the mean of the 13 terms, BLiMP accuracy is
58.90% (1 epoch) and 66.50% (10 epochs).

Files in `Task3/results/`:

| File | Contents |
|---|---|
| `loss_epoch1.png`, `loss_full.png` | Experiment 1: training and validation loss, first epoch and all 10 epochs |
| `blimp_by_term.csv`, `blimp_by_term.png` | Experiment 2: accuracy per linguistic term, both models |
| `blimp_means.csv` | Mean over the 13 terms, accuracy over all pairs, number of correct pairs |
| `blimp_pairs_epoch1.csv`, `blimp_pairs_epoch10.csv` | Both scores of every pair |
| `blimp_pairs_epoch{1,10}_settings.json` | SHA-256 of the weights, tokenizer and code that produced the scores |

Seeds are fixed, but results can differ slightly between machines: e.g. a few BLiMP pairs use the same
sentence as good and bad, so they tie and rounding decides them (on an Apple M4 GPU we get 44,553 correct
pairs after 10 epochs instead of 44,552); the 13-term mean stays 68.99%.

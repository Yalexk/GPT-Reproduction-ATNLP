"""One shared 95/5 split of BabyLM, made on the TEXT, before any tokenization.

The split is drawn ONCE and saved in split.json (the first time this file is imported, or with
python split.py). Both the tokenizer (bpe_tokenizer.ipynb trains on
the training rows only) and the dataloader (dataloader.py builds the training and validation blocks)
read that file, so the tokenizer never sees a line of the text the GPT is validated on.

How the split is drawn (python split.py):
  1. keep the rows in their original order (consecutive rows are lines of the same conversation or book)
  2. cut them into pieces of PIECE_ROWS consecutive rows
  3. pick a random 5% of the pieces for validation (seed SEED); the other 95% are for training
Rows are never shuffled: inside a piece and across pieces they stay in document order. Large pieces
also keep most validation text far away from training text (BabyLM has no document labels, so this
is the closest we get to holding out whole conversations or books).

To draw a different split (e.g. another seed): change the settings below, run  python split.py
(it overwrites split.json), then retrain the tokenizer and the GPT.
"""
import json
import os
import torch
from datasets import load_dataset

PIECE_ROWS = 1000     # rows per piece (about 15,000 tokens = about 58 blocks of 256 tokens)
VAL_FRACTION = 0.05   # assignment: VAL SPLIT = 5% (random)
SEED = 42             # assignment: SEED = 42

SPLIT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.json")

ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")["train"]


def draw_split():
    """Pick the validation pieces at random and save them to split.json."""
    n_pieces = (len(ds) + PIECE_ROWS - 1) // PIECE_ROWS   # the last piece is shorter
    perm = torch.randperm(n_pieces, generator=torch.Generator().manual_seed(SEED))
    val_pieces = sorted(perm[:round(VAL_FRACTION * n_pieces)].tolist())
    with open(SPLIT_JSON, "w") as f:
        json.dump({"n_rows": len(ds), "piece_rows": PIECE_ROWS, "seed": SEED,
                   "val_fraction": VAL_FRACTION, "val_pieces": val_pieces}, f, indent=1)
    print(f"saved {SPLIT_JSON}: {len(val_pieces)} of {n_pieces} pieces for validation")


if __name__ == "__main__":
    draw_split()
else:
    # read the saved split; if it was never drawn (no split.json yet), draw and save it first
    if not os.path.exists(SPLIT_JSON):
        draw_split()
    with open(SPLIT_JSON) as f:
        split = json.load(f)
    assert split["n_rows"] == len(ds), "the dataset changed since the split was drawn"

    # turn the validation pieces into row numbers, in document order
    val_set = set(split["val_pieces"])
    piece_rows = split["piece_rows"]
    val_rows = [r for r in range(len(ds)) if r // piece_rows in val_set]
    train_rows = [r for r in range(len(ds)) if r // piece_rows not in val_set]

    # the two halves of the text, rows in document order
    train_ds = ds.select(train_rows)
    val_ds = ds.select(val_rows)

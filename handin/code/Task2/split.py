"""The shared 95/5 train/validation split of BabyLM, made on the text before tokenization.

Rows stay in document order, are cut into pieces of 1,000 rows, and a random 5% of the pieces (seed 42) is
held out. The split is saved in split.json; run  python split.py  to draw it again.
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

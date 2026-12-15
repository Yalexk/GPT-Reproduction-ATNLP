"""One shared 95/5 split of BabyLM, made on the TEXT, before any tokenization.

Both the tokenizer (bpe_tokenizer.ipynb trains on the training rows only) and the dataloader
(dataloader.py builds the training and validation blocks) import it, so the tokenizer never sees
a line of the text the GPT is validated on.

How the split works:
  1. keep the rows in their original order (consecutive rows are lines of the same conversation or book)
  2. cut them into pieces of PIECE_ROWS consecutive rows
  3. hold out a random 5% of the pieces (seed 42) for validation; the other 95% are for training
Rows are never shuffled: inside a piece and across pieces they stay in document order. Large pieces
also keep most validation text far away from training text (BabyLM has no document labels, so this
is the closest we get to holding out whole conversations or books).
"""
import torch
from datasets import load_dataset

PIECE_ROWS = 1000     # rows per piece (about 15,000 tokens = about 58 blocks of 256 tokens)
VAL_FRACTION = 0.05   # assignment: VAL SPLIT = 5% (random)
SEED = 42             # assignment: SEED = 42

ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")["train"]

# pick the validation pieces at random
n_rows = len(ds)
n_pieces = (n_rows + PIECE_ROWS - 1) // PIECE_ROWS   # the last piece is shorter
perm = torch.randperm(n_pieces, generator=torch.Generator().manual_seed(SEED))
n_val = round(VAL_FRACTION * n_pieces)
is_val_piece = torch.zeros(n_pieces, dtype=torch.bool)
is_val_piece[perm[:n_val]] = True

# turn pieces into row numbers; nonzero returns them sorted, so the rows stay in document order
piece_of_row = torch.arange(n_rows) // PIECE_ROWS
val_rows = torch.nonzero(is_val_piece[piece_of_row]).flatten().tolist()
train_rows = torch.nonzero(~is_val_piece[piece_of_row]).flatten().tolist()

# the two halves of the text, rows in document order
train_ds = ds.select(train_rows)
val_ds = ds.select(val_rows)

import os
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from bpe import BPETokenizer

SEQ_LEN, BATCH_SIZE = 256, 32

# file paths next to this script, so importing it from another folder (Task3) finds the same files
HERE = os.path.dirname(os.path.abspath(__file__))
ALL_PT = os.path.join(HERE, "all_ids.pt")

tokenizer = BPETokenizer.load(os.path.join(HERE, "..", "Task3", "bpe_merges.json"))  # merges file lives in Task3
VOCAB_SIZE = tokenizer.eos_id + 1  # use this for the embedding / output layer

# keep the rows in their original order: consecutive rows are lines of the same conversation or book,
# so a 256-token block of them gives the model real context to learn from.
# (train_test_split shuffles the rows, which mixed unrelated lines into every block)
ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")["train"]

# encode a split into one flat int16 tensor and separate the rows by a new line
def encode_split(split):
    ids = []
    for batch in split.iter(batch_size=10_000): # read rows in batches of 10,000
        text = "\n".join(t.rstrip("\n") for t in batch["text"]) + "\n"
        ids.extend(tokenizer.encode(text))
    assert max(ids) < 32768, "vocab too large for int16" # sanity check incase int16 is too small for vocab
    return torch.tensor(ids, dtype=torch.int16)

# tokenize the whole dataset once, in its original order, and going forward reuse the cached file
if os.path.exists(ALL_PT):
    all_ids = torch.load(ALL_PT)
else:
    all_ids = encode_split(ds)
    torch.save(all_ids, ALL_PT)

# 95/5 train test split with random seed 42, on the 256-token blocks (not on the rows),
# so validation blocks are stretches of real text like the training blocks
n_blocks = (len(all_ids) - 1) // SEQ_LEN
perm = torch.randperm(n_blocks, generator=torch.Generator().manual_seed(42))
n_val = round(0.05 * n_blocks)
val_blocks, train_blocks = perm[:n_val], perm[n_val:]

# Pack the dataset into non overlapping blocks of SEQ_LEN tokens
class PackedDataset(Dataset):
    def __init__(self, ids, seq_len=SEQ_LEN, blocks=None):
        self.ids, self.seq_len = ids, seq_len

        # which blocks of size SEQ_LEN belong to this split (default: every block we can make from the stream)
        self.blocks = blocks if blocks is not None else torch.arange((len(ids) - 1) // seq_len)

    # len(dataset) so we can know how many examples exist
    def __len__(self):
        return len(self.blocks)

    # dataset[i] returns example number i
    def __getitem__(self, i):
        # start position of the token block
        s = int(self.blocks[i]) * self.seq_len

        # get the SEQ_LEN number of tokens after the starting position
        x = self.ids[s : s + self.seq_len].long() # .long to conver int16 to int64

        # the same window shifted by one position to the right for next token prediction
        y = self.ids[s + 1 : s + self.seq_len + 1].long()

        # return the pair of shape (SEQ_LEN,)
        return x, y

train_dl = DataLoader(PackedDataset(all_ids, blocks=train_blocks), batch_size=BATCH_SIZE,
                      shuffle=True, drop_last=True)
val_dl   = DataLoader(PackedDataset(all_ids, blocks=val_blocks), batch_size=BATCH_SIZE,
                      shuffle=False)

import os
import hashlib
import torch
from torch.utils.data import Dataset, DataLoader
from bpe import BPETokenizer
from split import train_ds, val_ds  # the shared 95/5 text split, also used to train the tokenizer

SEQ_LEN, BATCH_SIZE = 256, 32

# file paths next to this script, so importing it from another folder (Task3) finds the same files
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PT = os.path.join(HERE, "train_ids.pt")
VAL_PT = os.path.join(HERE, "val_ids.pt")
MERGES = os.path.join(HERE, "..", "Task3", "bpe_merges.json")  # merges file lives in Task3

tokenizer = BPETokenizer.load(MERGES)
VOCAB_SIZE = tokenizer.eos_id + 1  # use this for the embedding / output layer

# encode a split into one flat int16 tensor and separate the rows by a new line.
# the rows stay in their original order: consecutive rows are lines of the same conversation or book,
# so a 256-token block of them gives the model real context to learn from
def encode_split(split):
    ids = []
    for batch in split.iter(batch_size=10_000): # read rows in batches of 10,000
        text = "\n".join(t.rstrip("\n") for t in batch["text"]) + "\n"
        ids.extend(tokenizer.encode(text))
    assert max(ids) < 32768, "vocab too large for int16" # sanity check incase int16 is too small for vocab
    return torch.tensor(ids, dtype=torch.int16)

# tokenize each half once and reuse the cached file going forward. The cache remembers which
# tokenizer made it, so after retraining the tokenizer the ids are rebuilt instead of reused
MERGES_SHA = hashlib.sha256(open(MERGES, "rb").read()).hexdigest()

def load_or_encode(path, split):
    if os.path.exists(path):
        cached = torch.load(path)
        if cached["merges_sha256"] == MERGES_SHA:
            return cached["ids"]
    ids = encode_split(split)
    torch.save({"ids": ids, "merges_sha256": MERGES_SHA}, path)
    return ids

train_ids = load_or_encode(TRAIN_PT, train_ds)  # training text only
val_ids = load_or_encode(VAL_PT, val_ds)        # validation text only (never seen by the tokenizer)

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

# blocks are shuffled every epoch for training (the text inside each block keeps its order)
train_dl = DataLoader(PackedDataset(train_ids), batch_size=BATCH_SIZE,
                      shuffle=True, drop_last=True)
val_dl   = DataLoader(PackedDataset(val_ids), batch_size=BATCH_SIZE,
                      shuffle=False)

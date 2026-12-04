import os
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from bpe import BPETokenizer 

SEQ_LEN, BATCH_SIZE = 256, 32
TRAIN_PT, VAL_PT = "train_ids.pt", "val_ids.pt"

tokenizer = BPETokenizer.load("bpe_merges.json")
VOCAB_SIZE = tokenizer.eos_id + 1  # use this for the embedding / output layer

# 95/5 train test split with random seed 42 
ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")["train"]
split = ds.train_test_split(test_size=0.05, seed=42)
train_ds, val_ds = split["train"], split["test"]

# encode a split into one flat int16 tensor and separate the rows by a new line
def encode_split(split):
    ids = []
    for batch in split.iter(batch_size=10_000): # read rows in batches of 10,000
        text = "\n".join(t.rstrip("\n") for t in batch["text"]) + "\n"
        ids.extend(tokenizer.encode(text))
    assert max(ids) < 32768, "vocab too large for int16" # sanity check incase int16 is too small for vocab
    return torch.tensor(ids, dtype=torch.int16)

# tokenize once and going forward reuse cached files
if os.path.exists(TRAIN_PT) and os.path.exists(VAL_PT):
    train_ids, val_ids = torch.load(TRAIN_PT), torch.load(VAL_PT)
else:
    train_ids, val_ids = encode_split(train_ds), encode_split(val_ds)
    torch.save(train_ids, TRAIN_PT)
    torch.save(val_ids, VAL_PT)

# Pack the dataset into non overlapping blocks of SEQ_LEN tokens
class PackedDataset(Dataset):
    def __init__(self, ids, seq_len=SEQ_LEN):
        self.ids, self.seq_len = ids, seq_len

        # find the number of blocks of size SEQ_LEN we can make from the current stream
        self.n = (len(ids) - 1) // seq_len

    # len(dataset) so we can know how many examples exist
    def __len__(self):
        return self.n

    # dataset[i] returns example number i
    def __getitem__(self, i):
        # start position of the token block
        s = i * self.seq_len

        # get the SEQ_LEN number of tokens after the starting position
        x = self.ids[s : s + self.seq_len].long() # .long to conver int16 to int64

        # the same window shifted by one position to the right for next token prediction
        y = self.ids[s + 1 : s + self.seq_len + 1].long()

        # return the pair of shape (SEQ_LEN,)
        return x, y

train_dl = DataLoader(PackedDataset(train_ids), batch_size=BATCH_SIZE,
                      shuffle=True, drop_last=True)
val_dl   = DataLoader(PackedDataset(val_ids), batch_size=BATCH_SIZE,
                      shuffle=False)

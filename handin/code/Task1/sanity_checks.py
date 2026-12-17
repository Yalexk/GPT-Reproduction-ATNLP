import math
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import GPT2

# general test case 1
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = GPT2(
    vocab_size=200,
    emb_dim=64,
    num_layers=2,
    num_heads=4,
    dropout=0.0,
    max_len=128,
).to(device)
model.eval()

# input: batch size 4, sequence length of 80
x = torch.randint(0, 200, (4, 80)).to(device)

# expected output shape of the model
expected_out_shape = torch.Size([4, 80, 200])

with torch.no_grad():
    out = model(x)

assert out.shape == expected_out_shape, f"wrong output shape, expected: {expected_out_shape}"

from torch.utils.data import Dataset, DataLoader

# minimal config
random.seed(42)
torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cpu':
    # small tensors can run faster with fewer CPU threads
    torch.set_num_threads(2)

V = 32
PAD = 0
BOS = 1
SEP = 2
EOS = 3
IGNORE = -100
MIN_LEN = 3
MAX_LEN = 6
TRAIN_SAMPLES = 4096
VAL_SAMPLES = 256
BATCH_SIZE = 64
NUM_WORKERS = 0

# synthetic copy dataset
class CopyDataset(Dataset):
    def __init__(self, n_samples):
        self.samples = []
        for _ in range(n_samples):
            L = random.randint(MIN_LEN, MAX_LEN)

            # tokens in [4..V-1], the other indices are reserved
            seq = torch.randint(4, V, (L,), dtype=torch.long)
            self.samples.append(seq)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    # full sequence: BOS + original sequence + SEP + copy + EOS
    # inputs and targets are shifted by one position
    max_len = 2 * max(seq.size(0) for seq in batch) + 2
    inputs = torch.full((len(batch), max_len), PAD, dtype=torch.long)
    targets = torch.full((len(batch), max_len), IGNORE, dtype=torch.long)

    for i, seq in enumerate(batch):
        L = seq.size(0)
        full_seq = torch.cat([
            torch.tensor([BOS]), seq, torch.tensor([SEP]), seq, torch.tensor([EOS])
        ])
        n = full_seq.size(0) - 1
        inputs[i, :n] = full_seq[:-1]

        # supervise only the copy and EOS; the random prefix cannot be predicted
        targets[i, L + 1:n] = full_seq[L + 2:]

    # padding mask: [B, 1, 1, seq_len]
    mask = (inputs != PAD).unsqueeze(1).unsqueeze(2)
    return inputs, targets, mask

def tokens_accuracy(logits, targets, ignore_idx=IGNORE):
    # logits: [B, seq_len, V], targets: [B, seq_len]
    preds = logits.argmax(dim=-1)
    mask = targets != ignore_idx
    correct = ((preds == targets) & mask).sum().item()
    total = mask.sum().item()

    return correct / max(1, total)


@torch.no_grad()
def eval_loop():
    model.eval()
    total_loss, total_acc, total_tokens = 0.0, 0.0, 0

    for inputs, targets, mask in val_dl:
        inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
        logits = model(inputs, mask)

        loss = criterion(logits.reshape(-1, V), targets.reshape(-1))
        n_tokens = (targets != IGNORE).sum().item()
        total_loss += loss.item() * n_tokens
        total_acc += tokens_accuracy(logits, targets) * n_tokens
        total_tokens += n_tokens

    return total_loss / total_tokens, total_acc / total_tokens

train_ds = CopyDataset(TRAIN_SAMPLES)
val_ds = CopyDataset(VAL_SAMPLES)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=NUM_WORKERS)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=NUM_WORKERS)

model = GPT2(
    vocab_size=V,
    emb_dim=64,
    num_layers=2,
    num_heads=4,
    dropout=0.0,
    max_len=2 * MAX_LEN + 2,
).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=IGNORE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 15
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss, total_tokens = 0.0, 0

    for inputs, targets, mask in train_dl:
        inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
        optimizer.zero_grad()

        logits = model(inputs, mask)
        loss = criterion(logits.reshape(-1, V), targets.reshape(-1))
        loss.backward()
        optimizer.step()

        n_tokens = (targets != IGNORE).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    val_loss, val_acc = eval_loop()
    print(f"Epoch {epoch} done | train_loss {total_loss / total_tokens:.4f} | val_loss {val_loss:.4f} | val_tok_acc {val_acc*100:.2f}%")

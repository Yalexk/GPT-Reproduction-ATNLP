import math, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.extend([os.path.join(HERE, "..", "Task1"), os.path.join(HERE, "..", "Task2")])
from transformer import GPT2
from dataloader import PackedDataset 

# configuration settings as provided in assignment spec
EMB_DIM = 512
N_LAYERS = 4
N_HEADS = 8
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1
VOCAB_SIZE = 8000
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0
SEED = 42

# set the  seed and device
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")

# set the model and optimizer
model = GPT2(vocab_size=VOCAB_SIZE, emb_dim=EMB_DIM, num_layers=N_LAYERS,
             num_heads=N_HEADS, dropout=DROPOUT,
             max_len=MAX_SEQUENCE_LENGTH).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# load in the training data: the training and validation token streams, made in Task2/dataloader.py
# from the shared 95/5 text split (Task2/split.py) that the tokenizer was also trained on
from dataloader import train_ids, val_ids
assert int(max(train_ids.max(), val_ids.max())) < VOCAB_SIZE

train_dl = DataLoader(PackedDataset(train_ids, MAX_SEQUENCE_LENGTH),
                      batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                      pin_memory=(device == "cuda"))
val_dl   = DataLoader(PackedDataset(val_ids, MAX_SEQUENCE_LENGTH),
                      batch_size=BATCH_SIZE, shuffle=False)

import time, json, math

EPOCHS = 10
EVAL_EVERY = 500 # run validation every 500 steps

@torch.inference_mode()
def evaluate():
    # turn dropout off
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for x, y in val_dl:
        # set x and y to the device running the training
        x, y = x.to(device), y.to(device)

        # get predictions (in the shape (B, T, vocab))
        logits = model(x)

        # find the total loss over all tokens
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1), reduction="sum")
        total_loss += loss.item() # convert the tensor to a python float
        total_tokens += y.numel()

    # switch dropout back on
    model.train()

    # return the average loss per token over whole set
    return total_loss / total_tokens

# store some metrics for plotting
history = {"train_steps": [], "train_loss": [], "val_steps": [], "val_loss": []}
best_val, step, t0 = float("inf"), 0, time.time()

# turn on dropout for training
model.train()
for epoch in range(1, EPOCHS + 1):
    for x, y in train_dl:
        # count the steps across all epochs for visualisation
        step += 1
        x, y = x.to(device), y.to(device)

        # forward pass and compare tokens with next token
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))

        # clear gradients and backpropagate
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        # record step number and training loss for visualisation
        history["train_steps"].append(step)
        history["train_loss"].append(loss.item())

        # evaluate every EVAL_EVERY steps for visualisation
        if step % EVAL_EVERY == 0:
            val_loss = evaluate()
            history["val_steps"].append(step)
            history["val_loss"].append(val_loss)
            recent = history["train_loss"][-EVAL_EVERY:]
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), os.path.join(HERE, "gpt2_babylm_best.pt"))
            print(f"epoch {epoch}/{EPOCHS} | step {step:>6} | "
                  f"train {sum(recent)/len(recent):.3f} | val {val_loss:.3f} "
                  f"(best {best_val:.3f}) | {time.time() - t0:.0f}s")

    # keep the model at the end of epoch 1
    if epoch == 1:
        torch.save(model.state_dict(), os.path.join(HERE, "gpt2_babylm_epoch1.pt"))

# final validation on the model once training has finished
if history["val_steps"][-1] != step:
    val_loss = evaluate()
    history["val_steps"].append(step)
    history["val_loss"].append(val_loss)
    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), os.path.join(HERE, "gpt2_babylm_best.pt"))

# final metrics
print(f"\nfinal val loss: {history['val_loss'][-1]:.3f} | "
      f"best val loss: {best_val:.3f} (perplexity {math.exp(best_val):.1f})")

# save model weights and data information
torch.save(model.state_dict(), os.path.join(HERE, "gpt2_babylm_final.pt"))
with open(os.path.join(HERE, "loss_history.json"), "w") as f:
    json.dump(history, f)

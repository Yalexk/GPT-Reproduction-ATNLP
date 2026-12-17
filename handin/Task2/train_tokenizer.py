import os

from bpe import BPETokenizer

# the shared 95/5 split of the text (split.py): the tokenizer trains on the training rows only,
# so it never sees the text the GPT is validated on (dataloader.py uses the same split)
from split import train_ds

tokenizer = BPETokenizer()
tokenizer.train(train_ds["text"], vocab_size=8000)
tokenizer.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Task3", "bpe_merges.json"))  # dataloader.py loads it from Task3

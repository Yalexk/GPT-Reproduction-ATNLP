import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import torch
import sys

# import our model and tokenizer from Task1 and Task2
HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent / "Task1"), str(HERE.parent / "Task2")])
from transformer import GPT2
from bpe import BPETokenizer
import matplotlib.pyplot as plt

OUTPUT_DIR = HERE / "results"
CACHE_DIR = HERE / "blimp_cache"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

from collections import Counter

BLIMP_COMMIT = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
archive_path = HERE / f"blimp-{BLIMP_COMMIT}.zip"
if not archive_path.exists():
    with urlopen(f"https://codeload.github.com/alexwarstadt/blimp/zip/{BLIMP_COMMIT}") as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
    archive_path.write_bytes(payload)

# each jsonl file contains 1,000 pairs for one paradigm
pairs = []
with zipfile.ZipFile(archive_path) as archive:
    for name in sorted(archive.namelist()):
        parts = name.split("/")
        if len(parts) == 3 and parts[1] == "data" and name.endswith(".jsonl"):
            with archive.open(name) as rows:
                pairs.extend(json.loads(row) for row in rows if row.strip())
sizes = Counter(p["UID"] for p in pairs)
assert len(pairs) == 67000 and len(sizes) == 67 and set(sizes.values()) == {1000}
assert len({(p["UID"], p["pairID"]) for p in pairs}) == len(pairs)
assert len({p["linguistics_term"] for p in pairs}) == 13
print("Pairs:", len(pairs), "Paradigms:", len({p["UID"] for p in pairs}))
print("Archive SHA256:", hashlib.sha256(archive_path.read_bytes()).hexdigest())
example = next(p for p in pairs if p["UID"] == "regular_plural_subject_verb_agreement_1" and str(p["pairID"]) == "0")
print(example["sentence_good"], example["sentence_bad"], example["linguistics_term"], sep="\n")

TOKENIZER_FILE = HERE / "bpe_merges.json"
CHECKPOINTS = {1: HERE / "gpt2_babylm_epoch1.pt", 10: HERE / "gpt2_babylm_final.pt"}
CONFIG = dict(vocab_size=8000, emb_dim=512, num_layers=4, num_heads=8, dropout=0.1, max_len=256)
ENCODING_NOTE = "Alex BPE, case preserved, newline context, no appended EOS"
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")

def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved.get("model_state_dict", saved.get("state_dict", saved))
    clean_state = {}
    for key, value in state.items():
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if key in clean_state:
            raise ValueError(f"Duplicate checkpoint key after prefix removal: {key}")
        clean_state[key] = value
    model = GPT2(**CONFIG)
    model.load_state_dict(clean_state)
    # switch dropout off for evaluation
    return model.to(device).eval()

tokenizer = BPETokenizer.load(TOKENIZER_FILE)
assert tokenizer.eos_id + 1 == CONFIG["vocab_size"]
prefix = tokenizer.encode("\n")
assert prefix == [10]

def encode(text):
    return prefix + tokenizer.encode(text)

@torch.inference_mode()
def score_sentence(model, token_ids):
    if len(token_ids) < 2:
        raise ValueError("Need a context ID and at least one target ID.")
    if len(token_ids) - 1 > model.position_embedding.num_embeddings:
        raise ValueError("Sentence exceeds model context. Check the encoding before evaluation.")
    model.eval()
    device = next(model.parameters()).device
    ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    # leave out the last token as we only need to predict up to this token
    logits = model(ids[:-1].unsqueeze(0))[0]
    # convert the logits to log probabilities over the vocabulary, shape (T, vocab_size)
    log_probs = logits.log_softmax(dim=-1)
    # get the log probability of the actual next token at each position
    positions = torch.arange(len(ids) - 1, device=device)
    return log_probs[positions, ids[1:]].sum().item()

def evaluate_pair(model, encode, pair):
    good = score_sentence(model, encode(pair["sentence_good"]))
    bad = score_sentence(model, encode(pair["sentence_bad"]))
    return {"good_score": good, "bad_score": bad, "correct": good > bad}

# check the shift and the case where both scores are equal
torch.manual_seed(42)
toy = GPT2(vocab_size=100, emb_dim=16, num_layers=1, num_heads=2, max_len=8).eval()
with torch.inference_mode():
    lp = toy(torch.tensor([[10, 25]]))[0].log_softmax(dim=-1)
    manual = (lp[0, 25] + lp[1, 80]).item()
score = score_sentence(toy, [10, 25, 80])
assert abs(manual - score) < 1e-5
same = evaluate_pair(toy, lambda ids: ids, {"sentence_good": [10, 25, 80], "sentence_bad": [10, 25, 80]})
assert not same["correct"]
print("Manual score matches. A tie earns zero.")

# check that we recover both sentences after tokenisation
for key in ("sentence_good", "sentence_bad"):
    text = example[key]
    assert tokenizer.decode(encode(text)[1:]) == text
    print(text, encode(text))

for epoch, path in CHECKPOINTS.items():
    print(epoch, evaluate_pair(load_model(path), encode, example))

from tqdm import tqdm

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)

@torch.inference_mode()
def score_batch(model, sequences):
    # pad on the right so earlier tokens cannot attend to the padding
    lengths = torch.tensor([len(seq) - 1 for seq in sequences])
    width = lengths.max().item()
    if width > CONFIG["max_len"] or lengths.min().item() < 1:
        raise ValueError("Check sequence lengths.")
    ids = torch.tensor([seq + [0] * (width + 1 - len(seq)) for seq in sequences],
                       dtype=torch.long, device=device)
    logits = model(ids[:, :-1])
    # select the next token from each row, shape (B, T)
    selected = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    # ignore positions added for padding when summing the scores
    valid = torch.arange(width, device=device)[None, :] < lengths.to(device)[:, None]
    return selected.masked_fill(~valid, 0).sum(1).tolist()

def score_side(model, group, key, batch_size=64):
    sequences = [encode(pair[key]) for pair in group]
    order = sorted(range(len(group)), key=lambda i: len(sequences[i]))
    scores = [None] * len(group)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        values = score_batch(model, [sequences[i] for i in indices])
        for i, value in zip(indices, values):
            scores[i] = value
    return scores

def run_checkpoint(epoch, path, pairs):
    # keep a separate results folder for each combination of model weights, merges and evaluation settings
    settings = dict(commit=BLIMP_COMMIT, epoch=epoch, checkpoint=file_hash(path),
                    tokenizer=file_hash(TOKENIZER_FILE), model_code=file_hash(sys.modules["transformer"].__file__),
                    config=CONFIG, prefix=prefix, bpe=file_hash(sys.modules["bpe"].__file__), encoding=ENCODING_NOTE)
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
    folder = CACHE_DIR / f"epoch{epoch}-{signature}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    model = load_model(path)
    # check that padding gives the same scores as evaluating one sentence at a time
    check_ids = [encode(p["sentence_good"]) for p in pairs[:5]]
    single = [score_sentence(model, seq) for seq in check_ids]
    torch.testing.assert_close(torch.tensor(score_batch(model, check_ids)), torch.tensor(single),
                               atol=1e-4, rtol=1e-5)
    chunks = []
    # save every 250 pairs so we can continue an interrupted run
    for start in tqdm(range(0, len(pairs), 250), desc=f"Epoch {epoch}"):
        group = pairs[start:start + 250]
        part = folder / f"pairs_{start:05d}.csv"
        if part.exists():
            frame = pd.read_csv(part, dtype={"pairID": str})
            expected = [(p["UID"], str(p["pairID"])) for p in group]
            if list(zip(frame.UID, frame.pairID)) != expected:
                raise ValueError(f"Unexpected examples in {part}")
        else:
            rows = []
            good_scores = score_side(model, group, "sentence_good")
            bad_scores = score_side(model, group, "sentence_bad")
            for pair, good, bad in zip(group, good_scores, bad_scores):
                result = dict(good_score=good, bad_score=bad, correct=good > bad)
                rows.append({**{k: pair[k] for k in ("UID", "pairID", "linguistics_term",
                                                     "sentence_good", "sentence_bad")},
                             "epoch": epoch, **result})
            frame = pd.DataFrame(rows)
            save_csv(frame, part)
        chunks.append(frame)
    frame = pd.concat(chunks, ignore_index=True)
    save_csv(frame, OUTPUT_DIR / f"blimp_pairs_epoch{epoch}.csv")
    shutil.copyfile(folder / "settings.json", OUTPUT_DIR / f"blimp_pairs_epoch{epoch}_settings.json")
    return frame

frames = [run_checkpoint(epoch, CHECKPOINTS[epoch], pairs)
          for epoch in sorted(CHECKPOINTS)]

results = pd.concat(frames, ignore_index=True)
assert results.groupby("epoch").size().to_dict() == {1: 67000, 10: 67000}
assert not results.duplicated(["epoch", "UID", "pairID"]).any()
assert results.correct.eq(results.good_score > results.bad_score).all()

summary = results.groupby(["linguistics_term", "epoch"]).correct.mean().mul(100).unstack()
means = pd.DataFrame({
    "mean across terms": summary.mean(),
    "accuracy across pairs": results.groupby("epoch").correct.mean() * 100,
    "correct pairs": results.groupby("epoch").correct.sum(),
    "assignment mean": pd.Series({1: 58.7, 10: 68.2})
})
# use percentage points for the difference between the two accuracies
summary["change_pp"] = summary[10] - summary[1]
summary.to_csv(OUTPUT_DIR / "blimp_by_term.csv")
means.to_csv(OUTPUT_DIR / "blimp_means.csv")
print(summary.round(2).to_string())
print(means.round(2).to_string())

plot_data = summary[[1, 10]].rename(columns={1: "Epoch 1", 10: "Epoch 10"})
plot_data.index = plot_data.index.str.replace("_", " ").str.capitalize()
colours = ["#92b9c9", "#00665f"]
ax = plot_data.plot.barh(figsize=(11, 7), xlim=(0, 100), width=0.78, color=colours)
ax.set(xlabel="Correct pairs (%)", ylabel="")
for colour, epoch in zip(colours, [1, 10]):
    mean = means.loc[epoch, "mean across terms"]
    ax.axvline(mean, color=colour, linestyle="--", label=f"Epoch {epoch} mean {mean:.1f}%")
ax.axvline(50, color="grey", linestyle=":", label="Chance 50%")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "blimp_by_term.png", dpi=180)
plt.close()

# compare paradigms within subject-verb agreement
agreement = results[results.linguistics_term == "subject_verb_agreement"]
by_paradigm = agreement.groupby(["UID", "epoch"]).correct.mean().unstack() * 100
print(by_paradigm.round(1).to_string())

# group the two paradigms for each condition using the first part of the paradigm name
condition = agreement.UID.str.split("_").str[0]
by_condition = agreement.groupby([condition, "epoch"]).correct.mean().unstack() * 100
by_condition.index.name = "condition"
print(by_condition.round(2).to_string())

# check how the model scored the same distractor at both epochs
example_rows = agreement[agreement.sentence_good == "The sketch of those trucks hasn't hurt Alan."]
print(example_rows[["epoch", "sentence_good", "sentence_bad", "good_score", "bad_score", "correct"]].to_string())

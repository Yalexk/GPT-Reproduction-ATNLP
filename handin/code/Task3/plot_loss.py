import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

OUTPUT_DIR = HERE / "results"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
history = json.loads((HERE / "loss_history.json").read_text())
steps = history["train_steps"][-1]
assert steps % 10 == 0
# one epoch contains the same number of batches on each pass through the training data
for limit, label in [(steps // 10, "epoch1"), (steps, "full")]:
    fig, ax = plt.subplots(figsize=(10, 4))
    for key, name, marker in [("train", "Training", None), ("val", "Validation", "o")]:
        values = pd.Series(history[key + "_loss"], index=history[key + "_steps"]).loc[:limit]
        ax.plot(values.index, values, color="#247781" if key == "train" else "#C45629", label=name, marker=marker, markersize=4,
                linewidth=0.7 if key == "train" else 2)
    ax.legend()
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy loss", title=f"Training through step {limit:,}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"loss_{label}.png", dpi=160)
    plt.close(fig)

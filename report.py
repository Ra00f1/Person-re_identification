"""Print the README results table and draw assets/cmc.png from results/*.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

from evaluate import RANKS, RESULTS_DIR

METHODS = [("hist", "Colour histogram"), ("resnet50", "ImageNet ResNet-50, untrained"),
           ("frozen", "Trained, ResNet frozen"), ("finetune", "Trained, last block fine-tuned")]


def main():
    results = []
    for name, label in METHODS:
        path = os.path.join(RESULTS_DIR, name + ".json")
        if os.path.exists(path):
            with open(path) as f:
                results.append((label, list(json.load(f)["splits"].values())))
    if not results:
        raise SystemExit("No results yet. Run evaluate.py or train.py first.")

    for kind, title in (("image", "One image per camera"), ("video", "Up to 16 frames per sequence")):
        print(f"\n**{title}**\n\n| Method | Splits | " + " | ".join(f"Rank-{r}" for r in RANKS) + " |")
        print("|---" * (len(RANKS) + 2) + "|")
        for label, splits in results:
            curves = np.array([s[kind] for s in splits])
            cells = [f"{curves[:, r - 1].mean():.1f}" for r in RANKS]
            print(f"| {label} | {len(splits)} | " + " | ".join(cells) + " |")
        people = len(results[0][1][0][kind])
        print("| Random guess | | " + " | ".join(f"{100 * r / people:.1f}" for r in RANKS) + " |")

    trained = [(label, s) for label, s in results if "train_image" in s[0]]
    for label, splits in trained:
        seen = np.mean([s["train_image"][0] for s in splits])
        new = np.mean([s["image"][0] for s in splits])
        print(f"\n{label}: Rank-1 is {seen:.1f} on training people, {new:.1f} on new people.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind, title in zip(axes, ("image", "video"), ("One image per camera", "Up to 16 frames per sequence")):
        ranks = np.arange(1, 21)
        for label, splits in results:
            ax.plot(ranks, np.mean([s[kind] for s in splits], axis=0)[:20], label=label)
        ax.plot(ranks, 100 * ranks / people, "--", color="grey", label="Random guess")
        ax.set(title=title, xlabel="Rank", xticks=(1, 5, 10, 15, 20), ylim=(0, 100))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Correct match in top k (%)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    os.makedirs("assets", exist_ok=True)
    fig.savefig("assets/cmc.png", dpi=150)


if __name__ == "__main__":
    main()

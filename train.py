"""Train on the official iLIDS-VID splits and score on the held-out people.

    python train.py --mode frozen       only the embedding layer learns
    python train.py --mode finetune     the last ResNet block learns too

Runs all 10 splits by default. Results are saved after every split, so an
interrupted run picks up where it stopped. Use --restart to start over.

The score always comes from the last epoch. Picking the best epoch by its test
score would be peeking.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DATA_DIR, CrossCameraSampler, FrameDataset, load_split
from evaluate import RESULTS_DIR, encode_people, model_encoder, save_results, score, summary
from model import ReIDModel, cross_camera_triplet_loss, train_transform

CHECKPOINT_DIR = "checkpoints"


def train_one_split(index, args, device):
    random.seed(index)
    np.random.seed(index)
    torch.manual_seed(index)

    train_people, test_people = load_split(index, args.data)
    assert not set(train_people) & set(test_people)

    dataset = FrameDataset(train_people, train_transform, args.data)
    loader = DataLoader(dataset, batch_sampler=CrossCameraSampler(dataset, args.people), num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=device == "cuda")

    model = ReIDModel(args.mode, len(train_people), pretrained=not args.no_pretrained).to(device)
    new_layers = [p for m in (model.embed, model.norm, model.classifier) for p in m.parameters()]
    groups = [{"params": new_layers, "lr": args.lr}]
    if args.mode == "finetune":
        groups.append({"params": model.last_block.parameters(), "lr": args.lr / 10})
    optimizer = torch.optim.Adam(groups, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    classify = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = []
    for epoch in range(args.epochs):
        model.train()
        started, losses = time.time(), []
        for images, labels, cams in loader:
            images, labels, cams = images.to(device), labels.to(device), cams.to(device)
            embeddings, logits = model(images)
            triplet = cross_camera_triplet_loss(embeddings, labels, cams)
            loss = triplet + classify(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became {loss.item()} in epoch {epoch + 1}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append((loss.item(), triplet.item()))
        schedule.step()
        total, triplet = np.mean(losses, axis=0)
        history.append(total)
        print(f"split {index}  epoch {epoch + 1}/{args.epochs}  loss {total:.3f}  "
              f"triplet {triplet:.3f}  {time.time() - started:.0f}s", flush=True)

    encode = model_encoder(model, device)
    result = score(encode_people(test_people, encode, args.data))
    # Score on the training people too: the gap shows how much it overfits
    result["train_image"] = score(encode_people(train_people, encode, args.data))["image"]
    result["loss"] = history

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save({"model": model.state_dict(), "mode": args.mode, "num_people": len(train_people), "split": index},
               os.path.join(CHECKPOINT_DIR, f"{args.mode}_split{index}.pt"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("frozen", "finetune"), required=True)
    parser.add_argument("--data", default=DATA_DIR)
    parser.add_argument("--splits", type=int, default=10, help="how many of the 10 official splits to run")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--people", type=int, default=8, help="people per batch, 4 images each; lower if out of memory")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--restart", action="store_true", help="ignore saved splits")
    parser.add_argument("--no-pretrained", action="store_true", help="random weights, for testing the code only")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on", torch.cuda.get_device_name() if device == "cuda" else "CPU (this will be slow)")

    name = args.mode + ("_random" if args.no_pretrained else "")
    config = {"epochs": args.epochs, "people": args.people, "lr": args.lr}
    path = os.path.join(RESULTS_DIR, name + ".json")
    done = {}
    if os.path.exists(path) and not args.restart:
        with open(path) as f:
            saved = json.load(f)
        if saved["config"] != config:
            raise SystemExit(f"{path} was made with {saved['config']}. Use the same settings or add --restart.")
        done = saved["splits"]

    for index in range(args.splits):
        if str(index) in done:
            print(f"split {index} already done")
            continue
        done[str(index)] = train_one_split(index, args, device)
        save_results(name, done, config)
        summary(name, done)


if __name__ == "__main__":
    main()

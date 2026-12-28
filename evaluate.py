"""Score a method on the 10 official iLIDS-VID splits. Only test people are used.

    python evaluate.py --method hist        colour histogram, no learning
    python evaluate.py --method resnet50    ImageNet ResNet-50, no training

Trained models are scored by train.py, which uses the functions below.
"image" matches one still per camera; "video" averages up to 16 frames per sequence.
"""
import argparse
import json
import os

import cv2
import numpy as np

from data import CAMERAS, DATA_DIR, frame_paths, image_path, list_people, load_split, read_rgb

RESULTS_DIR = "results"
RANKS = (1, 5, 10, 20)


def l2_normalize(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def cmc(query, gallery):
    """Percent of queries whose true match is in the top k, for every k.

    Row i of query and gallery is the same person. Ties count against us,
    so a model that outputs the same vector for everyone scores zero.
    """
    similarity = l2_normalize(query) @ l2_normalize(gallery).T
    position = (similarity >= np.diag(similarity)[:, None]).sum(axis=1)
    return np.array([(position <= k).mean() * 100 for k in range(1, len(query) + 1)])


def encode_people(people, encode, data_dir=DATA_DIR, frames=16):
    """Return {"image": [cam1, cam2], "video": [cam1, cam2]}, one row per person."""
    paths, owner = [], []
    for c, cam in enumerate(CAMERAS):
        for p, person in enumerate(people):
            sequence = frame_paths(person, cam, data_dir, limit=frames)
            paths += [image_path(person, cam, data_dir)] + sequence
            owner += [("image", c, p)] + [("video", c, p)] * len(sequence)
    vectors = l2_normalize(np.asarray(encode(paths), dtype=np.float64))
    out = {kind: np.zeros((2, len(people), vectors.shape[1])) for kind in ("image", "video")}
    for (kind, c, p), vector in zip(owner, vectors):
        out[kind][c, p] += vector
    return out


def score(features):
    """Camera 1 is the query, camera 2 the gallery."""
    return {kind: cmc(*cams).tolist() for kind, cams in features.items()}


def histogram_encoder(paths, stripes=6):
    """HSV histogram per horizontal stripe, so shirts are compared with shirts."""
    rows = []
    for path in paths:
        hsv = cv2.cvtColor(read_rgb(path), cv2.COLOR_RGB2HSV)
        parts = [cv2.calcHist([s], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).ravel()
                 for s in np.array_split(hsv, stripes)]
        rows.append(np.sqrt(np.concatenate(parts)))
    return np.array(rows)


def model_encoder(model, device, batch_size=64):
    import torch
    from model import eval_transform

    def encode(paths):
        model.eval()
        rows = []
        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = torch.stack([eval_transform(read_rgb(p)) for p in paths[i:i + batch_size]])
                rows.append(model(batch.to(device)).float().cpu().numpy())
        return np.concatenate(rows)
    return encode


def save_results(name, splits, config=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, name + ".json"), "w") as f:
        json.dump({"config": config or {}, "splits": splits}, f)


def summary(name, splits):
    for kind in ("image", "video"):
        curves = np.array([s[kind] for s in splits.values()])
        cells = [f"R{r} {curves[:, r - 1].mean():.1f} ± {curves[:, r - 1].std():.1f}" for r in RANKS]
        print(f"{name} [{kind}, {len(curves)} splits]  " + "  ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("hist", "resnet50"), required=True)
    parser.add_argument("--data", default=DATA_DIR)
    args = parser.parse_args()

    if args.method == "hist":
        encode = histogram_encoder
    else:
        import torch
        from model import ReIDModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Running on", device)
        encode = model_encoder(ReIDModel("baseline").to(device), device)

    # Nothing is learned here, so encode everyone once and reuse it for each split
    people = list_people(args.data)
    row = {person: i for i, person in enumerate(people)}
    features = encode_people(people, encode, args.data)
    splits = {}
    for i in range(10):
        test = [row[p] for p in load_split(i, args.data)[1]]
        splits[str(i)] = score({kind: cams[:, test] for kind, cams in features.items()})
    save_results(args.method, splits)
    summary(args.method, splits)


if __name__ == "__main__":
    main()

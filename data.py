"""iLIDS-VID loading, official splits, and the training batch sampler."""
import os
import random

import cv2
import numpy as np
import scipy.io
from torch.utils.data import Dataset, Sampler

DATA_DIR = "i-LIDS-VID"
SPLIT_FILE = os.path.join("train-test people splits", "train_test_splits_ilidsvid.mat")
CAMERAS = ("cam1", "cam2")


def read_rgb(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def list_people(data_dir=DATA_DIR):
    root = os.path.join(data_dir, "sequences")
    people = [set(p for p in os.listdir(os.path.join(root, cam)) if p.startswith("person")) for cam in CAMERAS]
    return sorted(people[0] & people[1])


def load_split(index, data_dir=DATA_DIR, split_file=SPLIT_FILE):
    """Return (train people, test people) for one of the 10 official splits.

    The readme shipped with the splits says the first half of each row is the test set.
    The row holds 1-based positions in the sorted folder list, not the folder numbers.
    """
    people = list_people(data_dir)
    order = scipy.io.loadmat(split_file)["ls_set"][index].astype(int) - 1
    if sorted(order) != list(range(len(people))):
        raise ValueError(f"Split file does not match the {len(people)} people in {data_dir}")
    half = len(order) // 2
    return [people[i] for i in order[half:]], [people[i] for i in order[:half]]


def image_path(person, cam, data_dir=DATA_DIR):
    """The single still image the dataset provides for a person and camera."""
    return os.path.join(data_dir, "images", cam, person, f"{cam}_{person}.png")


def frame_paths(person, cam, data_dir=DATA_DIR, limit=None):
    """Frames of a sequence in order. limit picks that many, evenly spaced."""
    folder = os.path.join(data_dir, "sequences", cam, person)
    names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    if limit and len(names) > limit:
        names = [names[i] for i in np.linspace(0, len(names) - 1, limit).round().astype(int)]
    return [os.path.join(folder, n) for n in names]


class FrameDataset(Dataset):
    """Every training frame, with its person label and camera."""

    def __init__(self, people, transform, data_dir=DATA_DIR):
        self.transform = transform
        self.items = []
        self.index = {}  # (label, camera) -> positions in self.items
        for label, person in enumerate(people):
            for cam_id, cam in enumerate(CAMERAS):
                paths = frame_paths(person, cam, data_dir)
                start = len(self.items)
                self.items += [(p, label, cam_id) for p in paths]
                self.index[label, cam_id] = range(start, len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, cam = self.items[i]
        return self.transform(read_rgb(path)), label, cam


class CrossCameraSampler(Sampler):
    """Batches of `people` identities with `per_camera` frames from each camera.

    Every anchor therefore has positives from the other camera, and all other
    people in the batch are candidate negatives.
    """

    def __init__(self, dataset, people=8, per_camera=2):
        self.index = dataset.index
        self.labels = sorted({label for label, _ in dataset.index})
        self.people, self.per_camera = people, per_camera

    def __len__(self):
        return len(self.labels) // self.people

    def __iter__(self):
        labels = random.sample(self.labels, len(self.labels))
        for b in range(len(self)):
            batch = []
            for label in labels[b * self.people:(b + 1) * self.people]:
                for cam in range(len(CAMERAS)):
                    batch += random.sample(self.index[label, cam], self.per_camera)
            yield batch

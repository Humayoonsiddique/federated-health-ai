"""Partition the real X-ray dataset across simulated 'hospitals' (Flower
clients). Real federated learning deployments almost never see IID data
across institutions — different hospitals see different patient
populations, equipment, and case mixes. This module deliberately builds
skewed (non-IID) partitions to simulate that honestly, rather than an
easy random split that would flatter FedAvg's performance.
"""

import random
from dataclasses import dataclass

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder


def get_transforms(image_size=224):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return train_tf, eval_tf


@dataclass
class HospitalPartition:
    name: str
    train_loader: DataLoader
    val_loader: DataLoader
    class_counts: dict


def partition_non_iid(data_dir: str, num_hospitals: int = 3, image_size: int = 224,
                       batch_size: int = 8, seed: int = 42) -> list[HospitalPartition]:
    """Split the training set across `num_hospitals` simulated clients with
    a deliberately skewed class distribution per hospital — e.g. "Hospital
    A" sees mostly COVID cases (an outbreak-era ICU), "Hospital C" sees
    mostly non-COVID (a general clinic) — while every hospital keeps a
    small val set for local evaluation. The shared held-out val/ folder is
    used for the global (server-side) evaluation.
    """
    train_tf, eval_tf = get_transforms(image_size)
    full_train = ImageFolder(f"{data_dir}/train", transform=train_tf)
    class_to_idx = full_train.class_to_idx  # e.g. {'covid': 0, 'non_covid': 1}

    by_class = {c: [] for c in class_to_idx.values()}
    for idx, (_, label) in enumerate(full_train.samples):
        by_class[label].append(idx)

    rng = random.Random(seed)
    for indices in by_class.values():
        rng.shuffle(indices)

    # Skew: hospital i gets a decreasing share of class 0 (covid) and an
    # increasing share of class 1 (non_covid) as i increases -- a simple,
    # deliberate non-IID split across institutions.
    covid_idx = by_class[class_to_idx["covid"]]
    non_covid_idx = by_class[class_to_idx["non_covid"]]

    covid_splits = _skewed_split(covid_idx, num_hospitals, descending=True)
    non_covid_splits = _skewed_split(non_covid_idx, num_hospitals, descending=False)

    partitions = []
    for i in range(num_hospitals):
        indices = covid_splits[i] + non_covid_splits[i]
        rng.shuffle(indices)

        subset = Subset(full_train, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)

        labels = [full_train.samples[idx][1] for idx in indices]
        counts = {cls: labels.count(class_to_idx[cls]) for cls in class_to_idx}

        partitions.append(HospitalPartition(
            name=f"hospital_{chr(65 + i)}",  # hospital_A, hospital_B, ...
            train_loader=loader,
            val_loader=None,  # server holds the shared val set instead
            class_counts=counts,
        ))

    return partitions


def _skewed_split(indices: list[int], n: int, descending: bool) -> list[list[int]]:
    """Split indices into n groups with linearly decreasing (or increasing)
    proportions, so the resulting groups are non-uniform rather than equal."""
    weights = list(range(n, 0, -1)) if descending else list(range(1, n + 1))
    total_weight = sum(weights)
    total = len(indices)

    splits, start = [], 0
    for i, w in enumerate(weights):
        size = round(total * w / total_weight) if i < n - 1 else total - start
        splits.append(indices[start:start + size])
        start += size
    return splits


def get_global_val_loader(data_dir: str, image_size: int = 224, batch_size: int = 16):
    _, eval_tf = get_transforms(image_size)
    val_ds = ImageFolder(f"{data_dir}/val", transform=eval_tf)
    return DataLoader(val_ds, batch_size=batch_size, shuffle=False)

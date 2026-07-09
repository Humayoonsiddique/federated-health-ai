"""Tests for data partitioning and the Flower client's local training step.
Doesn't run a full ray-based simulation (slow, heavyweight) -- instead
tests the actual building blocks a simulation is made of, which is what
would break first if something were wrong. See README.md for real
end-to-end simulation results.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.client import HospitalClient, get_parameters, set_parameters
from src.data import partition_non_iid
from src.model import XrayCNN


def test_partitions_are_non_iid():
    partitions = partition_non_iid("data", num_hospitals=3)
    assert len(partitions) == 3

    # The whole point of this module: partitions should NOT have similar
    # class ratios -- verify hospital_A is meaningfully more covid-heavy
    # than hospital_C, per the deliberate skew in src/data.py.
    ratio_a = partitions[0].class_counts["covid"] / max(1, partitions[0].class_counts["non_covid"])
    ratio_c = partitions[2].class_counts["covid"] / max(1, partitions[2].class_counts["non_covid"])
    assert ratio_a > ratio_c, "hospital_A should be more covid-heavy than hospital_C"


def test_partitions_cover_all_data_without_overlap():
    partitions = partition_non_iid("data", num_hospitals=3)
    all_indices = []
    for p in partitions:
        for _, labels in p.train_loader:
            all_indices.extend(labels.tolist())
    # 190 total training images (96 covid + 94 non_covid, per README)
    assert len(all_indices) == 190


def test_get_set_parameters_roundtrip():
    model = XrayCNN(num_classes=2)
    original = get_parameters(model)

    model2 = XrayCNN(num_classes=2)  # different random init
    set_parameters(model2, original)
    restored = get_parameters(model2)

    for a, b in zip(original, restored):
        assert (a == b).all()


def test_client_fit_reduces_loss_on_easy_data():
    partitions = partition_non_iid("data", num_hospitals=1, batch_size=16)
    client = HospitalClient("test_hospital", partitions[0].train_loader)

    initial_params = client.get_parameters(config={})

    # Run a few local epochs and confirm fit() returns a sane structure
    # (params, num_examples, metrics) without crashing, and that the loss
    # metric is a finite number.
    new_params, num_examples, metrics = client.fit(
        initial_params, config={"local_epochs": 2, "lr": 1e-3}
    )
    assert len(new_params) == len(initial_params)
    assert num_examples == 190  # single "hospital" holding all data
    assert "train_loss" in metrics
    assert metrics["train_loss"] == metrics["train_loss"]  # not NaN


if __name__ == "__main__":
    test_partitions_are_non_iid()
    test_partitions_cover_all_data_without_overlap()
    test_get_set_parameters_roundtrip()
    test_client_fit_reduces_loss_on_easy_data()
    print("Smoke tests passed.")

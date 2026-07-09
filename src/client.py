"""Flower NumPyClient wrapping a single simulated hospital: trains locally
on its own (non-IID) partition and only ever sends model weight updates to
the server -- the raw X-ray images never leave the client. This is the
actual privacy-preserving mechanism, not a claim: fit() never returns or
transmits the train_loader's underlying image data, only
get_parameters()/set_parameters() operate on model weights.
"""

from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn

from src.model import XrayCNN


def get_parameters(model) -> list:
    return [val.cpu().numpy() for val in model.state_dict().values()]


def set_parameters(model, parameters: list):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, hospital_name: str, train_loader, device="cpu"):
        self.hospital_name = hospital_name
        self.train_loader = train_loader
        self.device = device
        self.model = XrayCNN(num_classes=2).to(device)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        local_epochs = config.get("local_epochs", 1)
        lr = config.get("lr", 1e-3)

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        total_loss, n_batches = 0.0, 0
        for _ in range(local_epochs):
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                logits, _ = self.model(images)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        num_examples = len(self.train_loader.dataset)
        return get_parameters(self.model), num_examples, {
            "hospital": self.hospital_name, "train_loss": avg_loss,
        }

    def evaluate(self, parameters, config):
        # Local hospitals in this simulation don't hold a separate val set
        # -- evaluation is centralized on a shared held-out set to measure
        # the GLOBAL model's real-world performance, which is the metric
        # that actually matters for federated learning (see src/data.py).
        set_parameters(self.model, parameters)
        return 0.0, len(self.train_loader.dataset), {}

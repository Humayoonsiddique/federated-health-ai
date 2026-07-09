"""Runs a real federated learning simulation: N simulated hospitals, each
training locally on its own non-IID partition, aggregated via FedAvg
(McMahan et al., 2017) over several communication rounds. Compares the
resulting global model against a centralized baseline trained on all data
pooled together, to show what federated learning costs (usually a small
accuracy gap) in exchange for never centralizing patient data.
"""

import argparse

import flwr as fl
import torch
import torch.nn as nn
from flwr.common import ndarrays_to_parameters

from src.client import HospitalClient, get_parameters, set_parameters
from src.data import get_global_val_loader, get_transforms, partition_non_iid
from src.model import XrayCNN


def evaluate_global_model(model, val_loader, device="cpu"):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(1, total)


def run_federated(data_dir: str, num_hospitals: int = 3, num_rounds: int = 10,
                   local_epochs: int = 2, batch_size: int = 8, image_size: int = 224):
    partitions = partition_non_iid(data_dir, num_hospitals=num_hospitals,
                                    image_size=image_size, batch_size=batch_size)
    val_loader = get_global_val_loader(data_dir, image_size=image_size)

    print("Hospital data partitions (non-IID by design):")
    for p in partitions:
        print(f"  {p.name}: {p.class_counts}")

    global_model = XrayCNN(num_classes=2)

    def client_fn(context):
        cid = int(context.node_config["partition-id"])
        return HospitalClient(partitions[cid].name, partitions[cid].train_loader).to_client()

    def evaluate_fn(server_round, parameters, config):
        set_parameters(global_model, parameters)
        acc = evaluate_global_model(global_model, val_loader)
        print(f"  [Round {server_round}] Global model val accuracy: {acc:.4f}")
        return 0.0, {"accuracy": acc}

    initial_parameters = ndarrays_to_parameters(get_parameters(global_model))

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_hospitals,
        min_available_clients=num_hospitals,
        initial_parameters=initial_parameters,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=lambda rnd: {"local_epochs": local_epochs, "lr": 1e-3},
    )

    print(f"\nRunning FedAvg simulation: {num_hospitals} hospitals, "
          f"{num_rounds} rounds, {local_epochs} local epochs/round\n")

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_hospitals,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def run_centralized_baseline(data_dir: str, epochs: int = 10, batch_size: int = 16,
                               image_size: int = 224):
    """Trains on ALL hospitals' data pooled together -- the thing federated
    learning exists to avoid doing with real patient data, used here only
    as a performance reference point."""
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    train_tf, eval_tf = get_transforms(image_size)
    train_ds = ImageFolder(f"{data_dir}/train", transform=train_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = get_global_val_loader(data_dir, image_size=image_size)

    model = XrayCNN(num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nCentralized baseline: {len(train_ds)} pooled images, {epochs} epochs\n")
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits, _ = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        acc = evaluate_global_model(model, val_loader)
        best_acc = max(best_acc, acc)
        print(f"  [Epoch {epoch + 1}] Centralized val accuracy: {acc:.4f}")

    print(f"\nCentralized baseline best accuracy: {best_acc:.4f}")
    return best_acc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["federated", "centralized", "both"], default="both")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--num-hospitals", type=int, default=3)
    p.add_argument("--num-rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=2)
    args = p.parse_args()

    if args.mode in ("federated", "both"):
        run_federated(args.data_dir, num_hospitals=args.num_hospitals,
                      num_rounds=args.num_rounds, local_epochs=args.local_epochs)
    if args.mode in ("centralized", "both"):
        run_centralized_baseline(args.data_dir, epochs=args.num_rounds)

"""A small CNN for chest X-ray binary classification (COVID vs non-COVID),
with dropout layers positioned so they can be kept active at inference
time for Monte Carlo Dropout uncertainty estimation (Gal & Ghahramani,
2016 — "Dropout as a Bayesian Approximation").
"""

import torch.nn as nn


class XrayCNN(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_p: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 56 -> 28

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
        )
        # named separately so Grad-CAM can hook the last conv layer's output
        self.last_conv = self.features[-4]

        self.dropout = nn.Dropout(p=dropout_p)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        features = self.features(x)
        pooled = self.pool(features).flatten(1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits, features  # return feature maps too, for Grad-CAM


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

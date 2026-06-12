"""Fusion strategies: weighted average and small MLP classifier over probabilities/features.
Assumes you have saved text and video models that can produce probabilities.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

def weighted_fusion(p_text, p_video, w_text=0.4, w_video=0.6):
    return w_text * p_text + w_video * p_video

class SimpleFusionMLP(nn.Module):
    def __init__(self, input_dim=2, hidden=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2)
        )

    def forward(self, x):
        return self.net(x)

def train_mlp(pairs, labels, epochs=20):
    X = torch.tensor(pairs).float()
    y = torch.tensor(labels).long()
    model = SimpleFusionMLP(input_dim=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        logits = model(X)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = torch.argmax(model(X), dim=1).numpy()
        print(classification_report(labels, preds))
    return model

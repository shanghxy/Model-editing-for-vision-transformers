import torch
import torch.nn as nn
from torch.nn import Linear
import numpy as np


def np2th(weights, conv=False):
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class classifier_vitb(nn.Module):
    def __init__(self, hidden_size=768, n_classes=1000):
        super(classifier_vitb, self).__init__()
        self.pred_head = Linear(hidden_size, n_classes)

    def load_from(self, path):
        weights = np.load(path)
        with torch.no_grad():
            self.pred_head.weight.copy_(np2th(weights["head/kernel"]).t())
            self.pred_head.bias.copy_(np2th(weights["head/bias"]).t())

    def forward(self, x):
        return self.pred_head(x)

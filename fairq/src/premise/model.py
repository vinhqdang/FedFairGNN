"""2-layer GCN with a sigmoid output (logits are returned; sigmoid applied in predict)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, 1)
        self.dropout = dropout

    def embed(self, x, edge_index):
        """First-layer representation H (pre-activation output of conv1)."""
        return self.conv1(x, edge_index)

    def forward(self, x, edge_index):
        h = F.relu(self.embed(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index).squeeze(-1)

    @torch.no_grad()
    def predict(self, x, edge_index):
        was_training = self.training
        self.eval()
        p = torch.sigmoid(self.forward(x, edge_index))
        self.train(was_training)
        return p

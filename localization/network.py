"""Query-conditioned temporal model over frozen image/text matching signals."""

import torch
from torch import nn
from torch.nn import functional as F

from localization.signals import NAMES


class Localizer(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Linear(len(NAMES), width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, dilation=d, padding=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(width, width, 1),
            )
            for d in (1, 2, 4, 8)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, x, valid):
        h = self.stem(x).transpose(1, 2)
        for layer in self.blocks:
            h = h + layer(h * valid[:, None])
        return self.head(h.transpose(1, 2))


def objective(pred, y, valid, variant):
    weights = pred.new_tensor([1.0, 12.0, 12.0])
    losses = F.binary_cross_entropy_with_logits(
        pred, y, pos_weight=weights, reduction="none"
    )
    per_task = (losses * valid.unsqueeze(-1)).sum((0, 1)) / valid.sum()
    cost = per_task[0]
    if variant != "region":
        cost = cost + 0.35 * (per_task[1] + per_task[2])
    if variant == "rank":
        # Within each video compare average positives against top-3 false alarms.
        fg = (y[:, :, 0] > 0) & valid
        bg = ~fg & valid
        score = pred[:, :, 0]
        hard = score.masked_fill(~bg, -1e4).topk(3, dim=1).values
        pos = (fg * score).sum(1) / fg.sum(1).clamp(min=1)
        keep = (hard > -9999) & fg.any(1, keepdim=True)
        margin = F.softplus(hard - pos[:, None] + 0.5)
        cost = cost + 0.12 * (margin * keep).sum() / keep.sum().clamp(min=1)
    return cost


def restore(name):
    model = Localizer()
    model.load_state_dict(
        torch.load(f"models/{name}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()

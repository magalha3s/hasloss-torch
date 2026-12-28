from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    from torch import Tensor

import torch
from torch import nn


class HLogLoss(nn.Module):
    reduction: Literal["mean", "sum"]

    def __init__(
        self, reduction: Literal["mean", "sum"] = "mean", eps: float = 1e-5
    ) -> None:
        super().__init__()

        self.reduction = reduction
        self.eps = eps

    def forward(self, pred: Tensor, label: Tensor) -> Tensor:

        if pred.shape != label.shape:
            raise RuntimeError(
                f"tensor shape mismatch pred={pred.shape} label={label.shape}"
            )

        if pred.device != label.device:
            raise RuntimeError(
                f"device mismatch pred={pred.device} label={label.device}"
            )

        one = torch.ones_like(pred)

        eps = one * self.eps

        log = -torch.log(one - torch.abs(pred - label) + eps)

        max = torch.stack((pred, label, one - label, one - pred))

        loss = log / (one + torch.max(max, dim=0).values)

        if self.reduction == "mean":
            loss = loss.mean()

        elif self.reduction == "sum":
            loss = loss.sum()

        return loss

    def __repr__(self) -> str:
        return super().__repr__()

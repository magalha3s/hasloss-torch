from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    from torch import Tensor

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)

class HLogLoss(nn.Module):
    reduction: Literal["mean", "sum"]

    def __init__(
        self,
        reduction: Literal["mean", "sum"] = "mean",
        normalize: bool = False,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        if reduction not in ["mean", "sum"]:
            raise ValueError(f"reduction='{reduction}' is invalid")

        if not isinstance(normalize, bool):
            raise TypeError(f"normalize='{normalize}' is invalid")

        if eps >= 1e-3:
            logger.warning(f"eps='{eps}' may cause instability")


        self.reduction = reduction

        self.normalize = normalize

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

        half = one * 0.5

        eps = one * self.eps

        log = -torch.log(one - torch.abs(pred - label) + eps)

        max = torch.stack((pred, label, one - label, one - pred))

        loss = log / (one + torch.max(max, dim=0).values)

        if self.normalize:
            loss /= (one + torch.abs(pred - half) + torch.abs(label - half))

        if self.reduction == "mean":
            loss = loss.mean()

        elif self.reduction == "sum":
            loss = loss.sum()

        return loss


class HLinearLoss(nn.Module):
    reduction: Literal["mean", "sum"]

    def __init__(
        self,
        reduction: Literal["mean", "sum"] = "mean",
        normalize: bool = False,
    ) -> None:
        super().__init__()

        if reduction not in ["mean", "sum"]:
            raise ValueError(f"reduction='{reduction}' is invalid")

        if not isinstance(normalize, bool):
            raise TypeError(f"normalize='{normalize}' is invalid")


        self.reduction = reduction

        self.normalize = normalize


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

        half = one * 0.5
        
        absd = torch.abs(pred - label)

        max = torch.stack((pred, label, one - label, one - pred))

        loss = absd / (one + torch.max(max, dim=0).values)

        if self.normalize:
            loss /= (one + torch.abs(pred - half) + torch.abs(label - half))

        if self.reduction == "mean":
            loss = loss.mean()

        elif self.reduction == "sum":
            loss = loss.sum()

        return loss

class HQuadraticLoss(nn.Module):
    reduction: Literal["mean", "sum"]

    def __init__(
        self,
        reduction: Literal["mean", "sum"] = "mean",
        normalize: bool = False,
    ) -> None:
        super().__init__()

        if reduction not in ["mean", "sum"]:
            raise ValueError(f"reduction='{reduction}' is invalid")

        if not isinstance(normalize, bool):
            raise TypeError(f"normalize='{normalize}' is invalid")


        self.reduction = reduction

        self.normalize = normalize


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

        half = one * 0.5
        
        absd = torch.pow(torch.abs(pred - label), 2)

        max = torch.stack((pred, label, one - label, one - pred))

        loss = absd / (one + torch.max(max, dim=0).values)

        if self.normalize:
            loss /= (one + torch.abs(pred - half) + torch.abs(label - half))

        if self.reduction == "mean":
            loss = loss.mean()

        elif self.reduction == "sum":
            loss = loss.sum()

        return loss

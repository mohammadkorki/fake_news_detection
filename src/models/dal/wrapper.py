from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .discriminators import MLPDiscriminator
from .grl import grad_reverse


@dataclass
class DALOutput:
    logits: torch.Tensor
    news_logits: torch.Tensor
    evidence_logits: torch.Tensor


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    mask = mask.unsqueeze(-1).float()
    x = x * mask
    denom = mask.sum(dim=dim).clamp(min=1.0)
    return x.sum(dim=dim) / denom


class DALWrapper(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        disc_hidden: int = 128,
        num_labels: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.news_disc = MLPDiscriminator(feature_dim, disc_hidden, num_labels)
        self.evidence_disc = MLPDiscriminator(feature_dim, disc_hidden, num_labels)

    def forward(self, batch: Any, grl_lambda: float | None = None) -> DALOutput:
        backbone_out = self.backbone(batch)
        news_words = backbone_out.news_word_embeds
        evidence_words = backbone_out.evidence_word_embeds

        news_mask = batch["news_attention_mask"]
        ev_mask = batch["evidence_attention_mask"]

        f_n = _masked_mean(news_words, news_mask, dim=1)
        f_e = _masked_mean(evidence_words, ev_mask, dim=2)

        if grl_lambda is not None:
            f_n = grad_reverse(f_n, grl_lambda)
            f_e = grad_reverse(f_e, grl_lambda)

        news_logits = self.news_disc(f_n)

        bsz, k, dim = f_e.shape
        ev_logits = self.evidence_disc(f_e.view(bsz * k, dim)).view(bsz, k, -1)
        ev_logits = ev_logits.mean(dim=1)

        return DALOutput(
            logits=backbone_out.logits,
            news_logits=news_logits,
            evidence_logits=ev_logits,
        )

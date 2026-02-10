from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class BackboneOutput:
    logits: torch.Tensor
    news_word_embeds: torch.Tensor
    evidence_word_embeds: torch.Tensor


class EvidenceBackbone(nn.Module):
    def forward(self, batch):  # type: ignore[override]
        raise NotImplementedError

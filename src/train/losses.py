from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def compute_losses(logits, news_logits, evidence_logits, labels) -> Dict[str, torch.Tensor]:
    lm = F.cross_entropy(logits, labels)
    ln = F.cross_entropy(news_logits, labels)
    le = F.cross_entropy(evidence_logits, labels)
    return {"lm": lm, "ln": ln, "le": le}

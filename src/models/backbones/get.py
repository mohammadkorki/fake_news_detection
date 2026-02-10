from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .base import BackboneOutput, EvidenceBackbone
from .common import TextEncoder, masked_mean


class SimpleGraphLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        return torch.matmul(attn, v)


class GETBackbone(EvidenceBackbone):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_labels: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = TextEncoder(vocab_size, embed_dim, hidden_dim, dropout=dropout)
        self.proj = nn.Linear(self.encoder.output_dim, hidden_dim)
        self.gnn1 = SimpleGraphLayer(hidden_dim)
        self.gnn2 = SimpleGraphLayer(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, batch: Any) -> BackboneOutput:
        news_ids = batch["news_input_ids"]
        news_mask = batch["news_attention_mask"]
        ev_ids = batch["evidence_input_ids"]
        ev_mask = batch["evidence_attention_mask"]

        bsz, k, l_e = ev_ids.shape
        news_hidden = self.proj(self.encoder(news_ids, news_mask))
        news_pool = masked_mean(news_hidden, news_mask)

        ev_flat = ev_ids.view(bsz * k, l_e)
        ev_mask_flat = ev_mask.view(bsz * k, l_e)
        ev_hidden = self.proj(self.encoder(ev_flat, ev_mask_flat))
        ev_hidden = ev_hidden.view(bsz, k, l_e, -1)
        ev_sentence = masked_mean(ev_hidden, ev_mask, dim=2)

        nodes = torch.cat([news_pool.unsqueeze(1), ev_sentence], dim=1)
        nodes = self.gnn1(nodes)
        nodes = torch.relu(nodes)
        nodes = self.gnn2(nodes)

        news_node = nodes[:, 0]
        evidence_pool = nodes[:, 1:].mean(dim=1)
        fused = self.dropout(news_node + evidence_pool)
        logits = self.classifier(fused)

        return BackboneOutput(
            logits=logits,
            news_word_embeds=news_hidden,
            evidence_word_embeds=ev_hidden,
        )

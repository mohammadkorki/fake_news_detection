from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .base import BackboneOutput, EvidenceBackbone
from .common import TextEncoder, masked_mean


class DeClareBackbone(EvidenceBackbone):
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
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, batch: Any) -> BackboneOutput:
        news_ids = batch["news_input_ids"]
        news_mask = batch["news_attention_mask"]
        ev_ids = batch["evidence_input_ids"]
        ev_mask = batch["evidence_attention_mask"]

        bsz, k, l_e = ev_ids.shape
        news_hidden = self.encoder(news_ids, news_mask)

        ev_flat = ev_ids.view(bsz * k, l_e)
        ev_mask_flat = ev_mask.view(bsz * k, l_e)
        ev_hidden = self.encoder(ev_flat, ev_mask_flat)

        news_pool = masked_mean(news_hidden, news_mask)
        news_pool = self.proj(news_pool)

        ev_hidden_proj = self.proj(ev_hidden)
        ev_hidden_proj = ev_hidden_proj.view(bsz, k, l_e, -1)

        news_pool_exp = news_pool.unsqueeze(1).unsqueeze(2)
        attn_logits = (ev_hidden_proj * news_pool_exp).sum(dim=-1)
        attn_logits = attn_logits.masked_fill(ev_mask == 0, -1e9)
        attn = torch.softmax(attn_logits, dim=-1)
        ev_sentence = (attn.unsqueeze(-1) * ev_hidden_proj).sum(dim=-2)

        sent_attn_logits = (ev_sentence * news_pool.unsqueeze(1)).sum(dim=-1)
        sent_attn = torch.softmax(sent_attn_logits, dim=1)
        evidence_pool = (sent_attn.unsqueeze(-1) * ev_sentence).sum(dim=1)

        fused = self.dropout(news_pool + evidence_pool)
        logits = self.classifier(fused)

        return BackboneOutput(
            logits=logits,
            news_word_embeds=self.proj(news_hidden),
            evidence_word_embeds=ev_hidden_proj,
        )

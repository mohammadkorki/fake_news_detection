from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from .base import BackboneOutput, EvidenceBackbone
from .common import masked_mean


class BertEvidenceBackbone(EvidenceBackbone):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        hidden_dim: int = 256,
        num_labels: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.proj = nn.Linear(self.encoder.config.hidden_size, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, batch: Any) -> BackboneOutput:
        news_ids = batch["news_input_ids"]
        news_mask = batch["news_attention_mask"]
        ev_ids = batch["evidence_input_ids"]
        ev_mask = batch["evidence_attention_mask"]

        bsz, k, l_e = ev_ids.shape
        news_out = self.encoder(input_ids=news_ids, attention_mask=news_mask)
        news_hidden = news_out.last_hidden_state

        ev_flat = ev_ids.view(bsz * k, l_e)
        ev_mask_flat = ev_mask.view(bsz * k, l_e)
        ev_out = self.encoder(input_ids=ev_flat, attention_mask=ev_mask_flat)
        ev_hidden = ev_out.last_hidden_state

        news_pool = masked_mean(news_hidden, news_mask, dim=1)
        news_pool = self.proj(news_pool)

        ev_hidden_proj = self.proj(ev_hidden)
        ev_hidden_proj = ev_hidden_proj.view(bsz, k, l_e, -1)

        news_pool_exp = news_pool.unsqueeze(1).unsqueeze(2)
        attn_logits = (ev_hidden_proj * news_pool_exp).sum(dim=-1)
        attn_mask = ev_mask.float()
        attn_logits = attn_logits.masked_fill(attn_mask == 0, -1e9)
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

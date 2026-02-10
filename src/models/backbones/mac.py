from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .base import BackboneOutput, EvidenceBackbone
from .common import TextEncoder, masked_mean


class MACBackbone(EvidenceBackbone):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_labels: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = TextEncoder(vocab_size, embed_dim, hidden_dim, dropout=dropout)
        self.proj = nn.Linear(self.encoder.output_dim, hidden_dim)
        self.word_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.sent_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, batch: Any) -> BackboneOutput:
        news_ids = batch["news_input_ids"]
        news_mask = batch["news_attention_mask"]
        ev_ids = batch["evidence_input_ids"]
        ev_mask = batch["evidence_attention_mask"]

        bsz, k, l_e = ev_ids.shape
        news_hidden = self.proj(self.encoder(news_ids, news_mask))

        ev_flat = ev_ids.view(bsz * k, l_e)
        ev_mask_flat = ev_mask.view(bsz * k, l_e)
        ev_hidden = self.proj(self.encoder(ev_flat, ev_mask_flat))
        ev_hidden = ev_hidden.view(bsz, k, l_e, -1)

        evidence_sentences = []
        for idx in range(k):
            ev_tok = ev_hidden[:, idx]
            ev_key_padding = ev_mask[:, idx] == 0
            attn_out, _ = self.word_attn(
                query=news_hidden,
                key=ev_tok,
                value=ev_tok,
                key_padding_mask=ev_key_padding,
            )
            ev_sentence = attn_out.mean(dim=1)
            evidence_sentences.append(ev_sentence)

        ev_sentence_stack = torch.stack(evidence_sentences, dim=1)
        sent_attn_out, _ = self.sent_attn(
            query=news_hidden.mean(dim=1, keepdim=True),
            key=ev_sentence_stack,
            value=ev_sentence_stack,
        )
        evidence_pool = sent_attn_out.squeeze(1)

        news_pool = masked_mean(news_hidden, news_mask)
        fused = self.dropout(news_pool + evidence_pool)
        logits = self.classifier(fused)

        return BackboneOutput(
            logits=logits,
            news_word_embeds=news_hidden,
            evidence_word_embeds=ev_hidden,
        )

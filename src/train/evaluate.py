from __future__ import annotations

from typing import Dict

import torch

from .metrics import f1_scores


def evaluate(model, dataloader, device) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            for k in batch:
                batch[k] = batch[k].to(device)
            out = model(batch)
            logits = out.logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            labels = batch["labels"].cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)
    return f1_scores(all_labels, all_preds)

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def f1_scores(y_true, y_pred) -> Dict[str, float]:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    labels = [0, 1]
    f1s = []
    for label in labels:
        tp = ((y_true == label) & (y_pred == label)).sum()
        fp = ((y_true != label) & (y_pred == label)).sum()
        fn = ((y_true == label) & (y_pred != label)).sum()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1s.append(f1)

    macro = float(np.mean(f1s))
    micro_tp = (y_true == y_pred).sum()
    micro = float(micro_tp / len(y_true))
    return {"f1_macro": macro, "f1_micro": micro}

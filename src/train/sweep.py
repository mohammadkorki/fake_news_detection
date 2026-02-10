from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.train.trainer import train_one_seed
from src.utils.config import load_config
from src.utils.logging import save_json, setup_logging


def main() -> None:
    setup_logging()
    config, _ = load_config()
    grid = config["dal"].get("grid", [0.001, 0.01, 0.1, 1.0])
    seeds = config["train"].get("seeds", [1, 2, 3, 4, 5])

    sweep_results: List[Dict[str, Any]] = []
    best = None
    best_score = -1.0

    for alpha, beta in itertools.product(grid, grid):
        config["dal"]["alpha"] = alpha
        config["dal"]["beta"] = beta
        logging.info(f"Sweep alpha={alpha}, beta={beta}")
        results = []
        for seed in seeds:
            results.append(train_one_seed(config, seed))
        f1_macro = [r["f1_macro"] for r in results]
        mean_macro = float(np.mean(f1_macro)) if f1_macro else 0.0
        sweep_results.append({"alpha": alpha, "beta": beta, "f1_macro_mean": mean_macro})
        if mean_macro > best_score:
            best_score = mean_macro
            best = {"alpha": alpha, "beta": beta}

    output = {"results": sweep_results, "best": best}
    save_json(Path(config["train"].get("sweep_results_path", "sweep_results.json")), output)


if __name__ == "__main__":
    main()

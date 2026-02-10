from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_bert, collate_simple
from src.data.datasets import EvidenceDataset, build_vocab
from src.data.splits import split_cross_platform, split_cross_topic
from src.models.backbones.bert_evidence import BertEvidenceBackbone
from src.models.backbones.declare import DeClareBackbone
from src.models.backbones.get import GETBackbone
from src.models.backbones.mac import MACBackbone
from src.models.dal.wrapper import DALWrapper
from src.train.evaluate import evaluate
from src.train.losses import compute_losses
from src.utils.config import load_config
from src.utils.logging import save_json, setup_logging
from src.utils.seed import get_device, set_seed


BACKBONES = {
    "bert": BertEvidenceBackbone,
    "declare": DeClareBackbone,
    "mac": MACBackbone,
    "get": GETBackbone,
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_splits(config: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    data_cfg = config["data"]
    split_cfg = config["split"]
    data_dir = Path(data_cfg["data_dir"])

    if split_cfg["type"] == "cross_platform":
        snopes = read_jsonl(data_dir / "snopes.jsonl")
        politifact = read_jsonl(data_dir / "politifact.jsonl")
        records = snopes + politifact
        train, val, test = split_cross_platform(
            records,
            train_platform=split_cfg["train_platform"],
            test_platform=split_cfg["test_platform"],
            val_ratio=split_cfg.get("val_ratio", 0.1),
            seed=split_cfg.get("seed", 42),
        )
    else:
        if "data_path" in data_cfg and data_cfg["data_path"]:
            records = read_jsonl(Path(data_cfg["data_path"]))
        else:
            records = read_jsonl(data_dir / data_cfg["dataset"])
        train, val, test = split_cross_topic(
            records,
            train_ratio=split_cfg.get("train_ratio", 0.7),
            val_ratio=split_cfg.get("val_ratio", 0.1),
            test_ratio=split_cfg.get("test_ratio", 0.2),
            num_topics=split_cfg.get("num_topics", 15),
            seed=split_cfg.get("seed", 42),
        )

    return {"train": train, "val": val, "test": test}


def set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad = flag


def build_model(config: Dict[str, Any], vocab_size: int | None) -> torch.nn.Module:
    model_cfg = config["model"]
    backbone_name = model_cfg["backbone"]
    if backbone_name == "bert":
        backbone = BertEvidenceBackbone(
            model_name=model_cfg.get("bert_name", "bert-base-uncased"),
            hidden_dim=model_cfg.get("hidden_dim", 256),
            num_labels=model_cfg.get("num_labels", 2),
            dropout=model_cfg.get("dropout", 0.1),
        )
        feature_dim = model_cfg.get("hidden_dim", 256)
    else:
        if vocab_size is None:
            raise ValueError("vocab_size required for non-BERT backbones")
        backbone_cls = BACKBONES[backbone_name]
        backbone = backbone_cls(
            vocab_size=vocab_size,
            embed_dim=model_cfg.get("embed_dim", 128),
            hidden_dim=model_cfg.get("hidden_dim", 128),
            num_labels=model_cfg.get("num_labels", 2),
            dropout=model_cfg.get("dropout", 0.1),
        )
        feature_dim = model_cfg.get("hidden_dim", 128)

    if config["dal"]["enabled"]:
        return DALWrapper(
            backbone=backbone,
            feature_dim=feature_dim,
            disc_hidden=config["dal"].get("disc_hidden", 128),
            num_labels=model_cfg.get("num_labels", 2),
        )
    return backbone


def train_one_seed(config: Dict[str, Any], seed: int) -> Dict[str, Any]:
    set_seed(seed, deterministic=config["train"].get("deterministic", True))
    device = get_device(config["train"].get("use_cuda", True))

    splits = build_splits(config)
    max_k = config["data"]["max_k"]
    max_len = config["data"]["max_len"]

    train_ds = EvidenceDataset(path=Path(""), records=splits["train"], max_k=max_k)
    val_ds = EvidenceDataset(path=Path(""), records=splits["val"], max_k=max_k)
    test_ds = EvidenceDataset(path=Path(""), records=splits["test"], max_k=max_k)

    model_cfg = config["model"]
    if model_cfg["backbone"] == "bert":
        model = build_model(config, vocab_size=None)
        tokenizer = model.backbone.tokenizer if isinstance(model, DALWrapper) else model.tokenizer
        collate_fn = lambda batch: collate_bert(batch, tokenizer, max_len=max_len, max_k=max_k)
    else:
        vocab = build_vocab([train_ds], min_freq=config["data"].get("min_freq", 1))
        train_ds.vocab = vocab
        val_ds.vocab = vocab
        test_ds.vocab = vocab
        model = build_model(config, vocab_size=len(vocab))
        collate_fn = lambda batch: collate_simple(batch, vocab, max_len=max_len, max_k=max_k)

    model.to(device)

    train_loader = DataLoader(
        train_ds,
        batch_size=config["train"].get("batch_size", 16),
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=config["train"].get("batch_size", 16), collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config["train"].get("batch_size", 16), collate_fn=collate_fn)

    lr = config["train"].get("lr", 1e-4)
    if isinstance(model, DALWrapper):
        optimizer_main = torch.optim.Adam(model.backbone.parameters(), lr=lr)
        optimizer_disc = torch.optim.Adam(
            list(model.news_disc.parameters()) + list(model.evidence_disc.parameters()), lr=lr
        )
    else:
        optimizer_main = torch.optim.Adam(model.parameters(), lr=lr)
        optimizer_disc = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = -1.0
    best_state = None
    patience = config["train"].get("patience", 10)
    wait = 0

    use_grl = config["dal"].get("use_grl", False)
    alpha = config["dal"].get("alpha", 0.1)
    beta = config["dal"].get("beta", 0.1)

    for epoch in range(config["train"].get("epochs", 5)):
        model.train()
        for batch in train_loader:
            for k in batch:
                batch[k] = batch[k].to(device)

            if isinstance(model, DALWrapper):
                set_requires_grad(model.backbone, False)
                set_requires_grad(model.news_disc, True)
                set_requires_grad(model.evidence_disc, True)
                out = model(batch, grl_lambda=None)
                losses = compute_losses(out.logits, out.news_logits, out.evidence_logits, batch["labels"])
                loss_disc = losses["ln"] + losses["le"]
                optimizer_disc.zero_grad()
                loss_disc.backward()
                optimizer_disc.step()

                set_requires_grad(model.backbone, True)
                set_requires_grad(model.news_disc, False)
                set_requires_grad(model.evidence_disc, False)
                grl_lambda = 1.0 if use_grl else None
                out = model(batch, grl_lambda=grl_lambda)
                losses = compute_losses(out.logits, out.news_logits, out.evidence_logits, batch["labels"])
                if use_grl:
                    loss_main = losses["lm"] + alpha * losses["ln"] + beta * losses["le"]
                else:
                    loss_main = losses["lm"] - alpha * losses["ln"] - beta * losses["le"]
                optimizer_main.zero_grad()
                loss_main.backward()
                optimizer_main.step()
            else:
                out = model(batch)
                loss = torch.nn.functional.cross_entropy(out.logits, batch["labels"])
                optimizer_main.zero_grad()
                loss.backward()
                optimizer_main.step()

        if isinstance(model, DALWrapper):
            eval_model = model
        else:
            eval_model = model

        val_metrics = evaluate(eval_model, val_loader, device)
        logging.info(f"Epoch {epoch} val: {val_metrics}")
        if val_metrics["f1_macro"] > best_val:
            best_val = val_metrics["f1_macro"]
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, device)
    return {"seed": seed, "val_f1_macro": best_val, **test_metrics}


def main() -> None:
    setup_logging()
    config, _ = load_config()

    seeds = config["train"].get("seeds", [1, 2, 3, 4, 5])
    results = []
    for seed in seeds:
        logging.info(f"Running seed {seed}")
        result = train_one_seed(config, seed)
        results.append(result)

    f1_macro = [r["f1_macro"] for r in results]
    f1_micro = [r["f1_micro"] for r in results]
    summary = {
        "results": results,
        "f1_macro_mean": float(np.mean(f1_macro)) if f1_macro else 0.0,
        "f1_macro_std": float(np.std(f1_macro)) if f1_macro else 0.0,
        "f1_micro_mean": float(np.mean(f1_micro)) if f1_micro else 0.0,
        "f1_micro_std": float(np.std(f1_micro)) if f1_micro else 0.0,
    }

    output_path = Path(config["train"].get("results_path", "results.json"))
    save_json(output_path, summary)
    logging.info(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()

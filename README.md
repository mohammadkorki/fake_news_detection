# DAL: Out-of-Distribution Evidence-aware Fake News Detection

This repo implements the research project from:
"Out-of-distribution Evidence-aware Fake News Detection via Dual Adversarial Debiasing (DAL)".

It provides a modular evidence-aware fake news detection framework with multiple backbones and a plug-and-play DAL module. The code supports OOD evaluation under cross-platform and cross-topic splits, and includes reproducible training with multiple seeds.

**Quickstart (toy data)**
```bash
python -m src.train.trainer --config configs/experiments/cross_platform.yaml --override data.data_dir=toy_data model.backbone=declare dal.enabled=true
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Format
Unified JSONL schema (one JSON per line):
```json
{
  "id": "str",
  "news_text": "str",
  "evidences": ["str", "str", "..."],
  "label": 0,
  "platform": "snopes" | "politifact",
  "topic": "optional"
}
```
Notes:
- Evidences are padded or truncated to `max_k` (default 10).
- `topic` is optional. If missing, topics are inferred by LDA during cross-topic splitting.

## Download and Prepare Data
The script downloads Snopes and PolitiFact zips if URLs are provided and then builds a unified JSONL.
```bash
python -m src.data.download_and_prepare --out_dir data/ --top_k 10 \
  --snopes_url <SNOPES_ZIP_URL> --politifact_url <POLITIFACT_ZIP_URL>
```
Manual placement:
- Put `snopes.zip` and `politifact.zip` into `data/raw_zips/`.
- The script will unzip to `data/raw/{snopes,politifact}/`.

If downloads fail, you can still run on `toy_data/` for smoke tests.

## Cross-Platform Experiments
Train on one platform and test on the other.
```bash
# Snopes -> PolitiFact
python -m src.train.trainer --config configs/experiments/cross_platform.yaml \
  --override split.train_platform=snopes split.test_platform=politifact

# PolitiFact -> Snopes
python -m src.train.trainer --config configs/experiments/cross_platform.yaml \
  --override split.train_platform=politifact split.test_platform=snopes
```

## Cross-Topic Experiments
Topics are split into disjoint train/val/test topic sets. If `topic` is missing, LDA is used.
```bash
python -m src.train.trainer --config configs/experiments/cross_topic.yaml \
  --override data.dataset=snopes.jsonl split.num_topics=15
```

## Ablations
```bash
# DAL-news only
python -m src.train.trainer --config configs/experiments/ablation_news.yaml

# DAL-evidence only
python -m src.train.trainer --config configs/experiments/ablation_evidence.yaml
```

## Hyperparameter Sweep
```bash
python -m src.train.sweep --config configs/experiments/cross_platform.yaml
```
The sweep stores results in `sweep_results.json` and reports the best alpha/beta setting.

## Backbones
- `bert`: BERT evidence-aware baseline
- `declare`: DeClare-style BiLSTM + claim-aware attention baseline
- `mac`: hierarchical multi-head attention baseline (simplified but faithful)
- `get`: simplified graph-based baseline

Switch via `--override model.backbone=bert|declare|mac|get`.

## DAL Plug-and-Play
DAL can wrap any backbone that outputs word embeddings for news and evidences:
- `w_n`: news word embeddings `[B, L_n, d]`
- `w_ej`: evidence word embeddings `[B, K, L_e, d]`
DAL adds two discriminators:
- news discriminator uses `f_n = mean_pool(w_n)`
- evidence discriminator uses `f_ej = mean_pool(w_ej)` before any interaction
- evidence discriminator logits are averaged over evidences

Losses:
- `lm = CE(y, y_hat)`
- `ln = CE(y, y_hat_news)`
- `le = CE(y, y_hat_evidence)`
- `l = lm - alpha*ln - beta*le` (loss subtraction)

Training alternates (Algorithm 1):
1. Freeze backbone, update discriminators to minimize `ln + le`.
2. Freeze discriminators, update backbone to minimize `l`.

The code also supports gradient reversal (`dal.use_grl=true`), which uses `l = lm + alpha*ln + beta*le` with GRL.

## Troubleshooting Downloads
- If downloads fail, place the zips manually in `data/raw_zips/`.
- If raw data is missing, use the `toy_data/` smoke test command in this README.

## Paper Mapping
- Eq. (7)-(10): pooling and discriminators are in `src/models/dal/wrapper.py` and `src/models/dal/discriminators.py`.
- Eq. (16)-(17): training objective is implemented in `src/train/trainer.py` with `losses.py`.
- Algorithm 1 alternating optimization: implemented in `src/train/trainer.py` (Step A/Step B loop).

## Repo Structure
```
src/
  data/
    datasets.py
    splits.py
    collate.py
  models/
    backbones/
      bert_evidence.py
      declare.py
      mac.py
      get.py
    dal/
      grl.py
      discriminators.py
      wrapper.py
  train/
    trainer.py
    losses.py
    metrics.py
    evaluate.py
  utils/
    config.py
    seed.py
    logging.py
configs/
  base.yaml
  experiments/
    cross_platform.yaml
    cross_topic.yaml
    ablation_news.yaml
    ablation_evidence.yaml
```

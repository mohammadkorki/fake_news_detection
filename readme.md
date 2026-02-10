You are a senior ML engineer. Implement the full research project described in the paper.pdf in root of project:
“Out-of-distribution Evidence-aware Fake News Detection via Dual Adversarial Debiasing (DAL)”.
Build a clean, reproducible PyTorch codebase that can train/evaluate evidence-aware fake news detection backbones with the DAL plug-and-play module under OOD settings.

GOALS
1) Implement a modular evidence-aware fake news detection framework with:
   - dataset loading for (news, evidences[], label) format
   - evidence-aware backbones (at least: BERT evidence-aware baseline, DeClare-style attention baseline, MAC-style hierarchical attention baseline, and a simplified GET-style graph baseline OR a faithful GET if feasible)
   - DAL module: news-aspect and evidence-aspect debiasing discriminators with gradient reversal / adversarial loss
   - OOD evaluations: cross-platform + cross-topic splits
   - metrics: F1-macro and F1-micro
   - reproducibility: seeds, deterministic settings, config system

2) Make DAL plug-and-play:
   - can wrap any backbone that produces:
     - word embeddings for news: w_n (shape [L_n, d])
     - word embeddings for each evidence: w_ej (shape [L_ej, d])
     - final prediction y_hat from main model using news-evidence interactions
   - DAL adds two discriminators:
     - news discriminator uses f_n = mean_pool(w_n)
     - evidence discriminator uses f_ej = mean_pool(w_ej) before any news-evidence interaction
     - evidence discriminator prediction is average over evidences
   - losses:
     - main loss: lm = CE(y, y_hat)
     - news loss: ln = CE(y, y_hat_news)
     - evidence loss: le = CE(y, y_hat_evidence)
     - overall: l = lm - alpha*ln - beta*le
   - Training alternates like Algorithm 1:
     Step A: freeze backbone, train discriminators to minimize ln and le
     Step B: freeze discriminators, train backbone to minimize l (gradient reversal effect)
   - Provide a gradient reversal layer implementation and also support the “loss subtraction” approach.

REPO STRUCTURE (required)
- README.md with:
  - setup instructions
  - expected dataset format
  - how to run cross-platform experiments
  - how to run cross-topic experiments
  - how to run ablations: DAL-news only, DAL-evidence only
  - hyperparameter grid for alpha/beta {0.001, 0.01, 0.1, 1.0}
- pyproject.toml or requirements.txt
- src/
  - data/
    - datasets.py (Dataset classes)
    - splits.py (cross-platform, cross-topic splitting utilities)
    - collate.py (batching variable # evidences, padding)
  - models/
    - backbones/
      - bert_evidence.py (BERT baseline: concat or cross-encoder style)
      - declare.py (DeClare-style BiLSTM + claim-aware attention)
      - mac.py (hierarchical multi-head attention; simplified but correct)
      - get.py (graph-based, simplified acceptable if faithful GET is too heavy)
    - dal/
      - grl.py (gradient reversal)
      - discriminators.py (MLP news/evidence)
      - wrapper.py (DALWrapper that can wrap any backbone)
  - train/
    - trainer.py (alternating optimization steps + logging)
    - losses.py
    - metrics.py (macro/micro F1)
    - evaluate.py
  - utils/
    - config.py (Hydra or argparse + yaml configs)
    - seed.py
    - logging.py
- configs/
  - base.yaml
  - experiments/
    - cross_platform.yaml
    - cross_topic.yaml
    - ablation_news.yaml
    - ablation_evidence.yaml

DATASETS (MUST IMPLEMENT — DO NOT SKIP)

Implement dataset download + preprocessing for the standard evidence-aware datasets used in the DAL paper:
- Snopes.zip and PolitiFact.zip (publicly released in prior evidence-aware fake news work; provide configurable URLs in config/env so links can be changed without code edits).

Create a script:
  python -m src.data.download_and_prepare --out_dir data/ --top_k 10

The script must:
1) Download both zips (if not already present), verify file exists, unzip into data/raw/{snopes,politifact}/.
   - Support manual placement: if user already put zips in data/raw_zips/, use them.
   - If download fails, print clear instructions and still allow running on toy_data/.

2) Parse raw files into a unified JSONL format saved at:
   data/processed/snopes.jsonl
   data/processed/politifact.jsonl

   Unified schema per line:
   {
     "id": str,
     "news_text": str,
     "evidences": [str, ... up to top_k],
     "label": 0/1,
     "platform": "snopes" | "politifact",
     "topic": optional str
   }

3) Evidence handling:
   - Always keep up to top_k=10 evidence snippets; if fewer, pad with empty strings OR a special PAD token.
   - Remove null/empty evidence strings, normalize whitespace.
   - Keep evidence ordering (assumed retrieval rank).

4) Label mapping (binary classification) consistent with the DAL paper’s common mapping:
   - Snopes: map "false" and "mostly false" -> 0; all other veracity labels -> 1
   - PolitiFact: map "pants on fire", "false", "mostly false" -> 0; all other veracity labels -> 1
   - Log counts of each raw label and the final 0/1 distribution.

5) Splits utilities:
   Provide functions to generate:
   A) Cross-platform:
      - Train/val on one platform, test on the other
      - Support both directions: Snopes->PolitiFact and PolitiFact->Snopes
      - Expose via config: train_platform, test_platform

   B) Cross-topic:
      - If "topic" exists in processed data, use it.
      - If not, compute topics via LDA over news_text (sklearn) with configurable num_topics (default 10–20).
      - Split by TOPICS (not by samples) into disjoint train/val/test topic sets with configurable ratios (default 70/10/20).
      - Ensure no topic leakage across splits.

6) Provide a standard Dataset + DataLoader path that can load:
   - data/processed/*.jsonl (preferred)
   - user-provided JSONL/CSV matching the unified schema

7) Include toy_data/ (tiny JSONL) committed in the repo:
   - toy_data/snopes_toy.jsonl
   - toy_data/politifact_toy.jsonl
   and a smoke-test command:
   python -m src.train.trainer --config configs/experiments/cross_platform.yaml --data toy_data/

8) README MUST include:
   - dataset format description
   - download_and_prepare usage
   - how cross-platform and cross-topic splits are produced
   - troubleshooting if downloads fail

CROSS-PLATFORM SETUP
- Train on platform A, validate on platform A
- Test on platform B
- Also support opposite direction (B->A)
Expose CLI flags or config to choose train_platform and test_platform.

CROSS-TOPIC SETUP
- Within a dataset, cluster by topic and split topics into train/val/test disjoint sets.
- Keep ratios configurable (default e.g. 70/10/20 by topics, not by samples).

MODEL DETAILS (must match paper-level behavior)
- Evidence count fixed to max_k evidences (default 10); pad or truncate.
- Max token length for news and evidence each 100 tokens (configurable).
- Word-level embeddings should be produced before interaction; DAL evidence discriminator MUST use embeddings before interaction.
- Main model uses:
  - feature encoder (BERT or BiLSTM etc.)
  - word-level interaction module to produce sentence embeddings for each evidence conditioned on news
  - sentence-level interaction to aggregate evidences and output y_hat
- If implementing simplified versions, keep the interface consistent and document simplifications in README.

TRAINING
- optimizer Adam
- early stopping on validation F1-macro with patience=10 epochs (like paper)
- run with N seeds (default 5) and report mean/std
- log results to console + save to a results.json

EXPERIMENTS TO INCLUDE
1) Baseline: backbone without DAL
2) DAL full (news + evidence)
3) Ablations:
   - DAL-news only (alpha>0, beta=0)
   - DAL-evidence only (alpha=0, beta>0)
4) Hyperparameter sweep for alpha and beta in {0.001, 0.01, 0.1, 1.0}
Provide a script (python -m ...) that runs sweeps and stores best config per setting.

QUALITY BAR
- code must run end-to-end with a toy dataset if real datasets are missing
- include a toy_data/ with small JSONL examples and a quickstart command
- write clean type hints and docstrings
- avoid hardcoding paths
- keep GPU optional (works on CPU)

DELIVERABLES
- Complete repo with all files created
- README instructions and example commands
- A “paper mapping” section in README explaining where each paper component is implemented:
  - Eq.(7)-(10) pooling and discriminator
  - Eq.(16)-(17) training objective
  - Algorithm 1 alternating optimization

IMPORTANT: Do not skip DAL. Implement it exactly as described, including alternating updates and both discriminators.

When you finish, output:
1) file tree
2) key commands to run
3) explanation of how DAL is integrated

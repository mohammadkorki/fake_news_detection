from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml


def _parse_value(value: str) -> Any:
    # Try JSON for numbers, lists, bools, null.
    try:
        return json.loads(value)
    except Exception:
        return value


def _set_nested(config: Dict[str, Any], key_path: str, value: Any) -> None:
    parts = key_path.split(".")
    cur = config
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def load_config() -> Tuple[Dict[str, Any], argparse.Namespace]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to yaml config")
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Override config entries. Example: --override train.seed=42 model.backbone=declare",
    )
    args, _ = parser.parse_known_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    for item in args.override:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        _set_nested(config, key, _parse_value(value))

    return config, args

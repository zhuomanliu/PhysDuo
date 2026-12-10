"""Configuration and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
import yaml
import torch

from .models import PairDynamics, SelfDynamics


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_self(config: dict) -> SelfDynamics:
    return SelfDynamics(**config["model"])


def build_pair(config: dict) -> PairDynamics:
    return PairDynamics(**config["model"])


def load_weights(model: torch.nn.Module, path: str | Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint must be a mapping: {path}")
    state = payload.get("model", payload.get("interaction", payload))
    model.load_state_dict(state, strict=True)

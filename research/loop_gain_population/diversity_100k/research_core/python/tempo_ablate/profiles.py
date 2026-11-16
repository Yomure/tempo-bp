"""Frozen parameter sets used in the paper."""

from __future__ import annotations

import json
from importlib import resources

from .decoder import TempoParams

SINGLE = ("bb72", "bb144")
ENSEMBLES = ("bb72-m10", "bb144-m15")


def _read(name: str) -> dict:
    return json.loads(resources.files(__package__).joinpath("profiles", f"{name}.json").read_text())


def load_profile(name: str) -> TempoParams:
    """Single-trajectory parameters: 'bb72' or 'bb144'."""
    if name not in SINGLE:
        raise KeyError(f"unknown profile {name!r}; choose from {SINGLE}")
    return TempoParams(**_read(name)["params"])


def load_ensemble(name: str) -> tuple[list[TempoParams], int]:
    """Members and per-member iteration bound: 'bb72-m10' or 'bb144-m15'."""
    if name not in ENSEMBLES:
        raise KeyError(f"unknown ensemble {name!r}; choose from {ENSEMBLES}")
    data = _read(name)
    return [TempoParams(**m) for m in data["members"]], int(data["member_iter"])

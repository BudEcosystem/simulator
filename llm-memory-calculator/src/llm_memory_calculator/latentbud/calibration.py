"""LatentBud's measured constants (``calibration.json``, written by ``tools/latentbud_calibration.py`` from E0).

Memory per padded token is a per-family constant times the hidden size, the same on every GPU (E0: RTX 3060 and L40S
agree to three digits), so memory entries are keyed by device type, precision, family and attention path.

Pass time depends on the device. An entry's ``eff`` and ``attn_eff`` are shares of the device's peak multiply rate, so
they carry to another device through its own peak. Lookup, most specific first (as ``decision_runtime``):

1. the device class and precision, the model's family (``calibrated``);
2. the same family on another device of the same architecture (an Ada entry for an L4) (``same-architecture``);
3. the same family on any device of the same type, the lowest efficiency and the highest floor, x 0.8 on the
   efficiencies (``estimated``);
4. another family on the device (BERT's constants stand in for a family never measured), x 0.8 (``estimated``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Tuple

from ..decision_runtime.calibration import class_aliases

_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")
CALIBRATED, SAME_ARCHITECTURE, ESTIMATED = "calibrated", "same-architecture", "estimated"
ESTIMATE_FACTOR = 0.8


@dataclass(frozen=True)
class TimeEntry:
    key: str
    device_class: str
    device_type: str
    architecture: str
    precision: str
    family: str
    eff: float
    alpha: float
    floor_a_ms: float
    floor_b_ms: float
    attn_eff: float
    threads: Optional[int]

    def floor_ms(self, layers: int) -> float:
        return self.floor_a_ms + self.floor_b_ms * layers

    def scaled(self, factor: float) -> "TimeEntry":
        return TimeEntry(**{**self.__dict__, "eff": self.eff * factor, "attn_eff": self.attn_eff * factor})


@lru_cache(maxsize=4)
def load(path: str = _PATH) -> Mapping[str, Any]:
    with open(path) as f:
        return json.load(f)


def time_entries(path: str = _PATH) -> Tuple[TimeEntry, ...]:
    out = []
    for key, e in load(path)["time"].items():
        out.append(TimeEntry(
            key=key, device_class=e["device_class"], device_type=e["device_type"],
            architecture=str(e.get("architecture") or "").upper(), precision=e["precision"], family=e["family"],
            eff=float(e["eff"]), alpha=float(e["alpha"]), floor_a_ms=float(e["floor_a_ms"]),
            floor_b_ms=float(e["floor_b_ms"]), attn_eff=float(e["attn_eff"]), threads=e.get("threads"),
        ))
    return tuple(out)


def memory_entry(device_type: str, precision: str, family: str, attention: str,
                 path: str = _PATH) -> Tuple[Optional[Mapping[str, Any]], str]:
    """(entry, basis) for activation memory; another attention path or family of the same device type stands in
    (``estimated``, the largest such ``k``) when this one was never measured."""
    mem = load(path)["memory"]
    exact = mem.get(f"{device_type}/{precision}/{family}/{attention}")
    if exact:
        return exact, CALIBRATED
    same_type = [v for k, v in mem.items() if k.startswith(f"{device_type}/{precision}/")]
    fam = [v for k, v in mem.items() if k.startswith(f"{device_type}/{precision}/{family}/")]
    pool = fam or same_type
    if not pool:
        return None, ESTIMATED
    worst = max(pool, key=lambda v: (v["k_bytes_per_hidden_token"], v["s_bytes_per_nL2"]))
    return worst, ESTIMATED


def host(path: str = _PATH) -> Mapping[str, Any]:
    return load(path)["host"]


def request_path_entry(device_class: str, device_type: str,
                       path: str = _PATH) -> Tuple[Optional[Mapping[str, Any]], str]:
    """(entry, basis) for the request path (the serial per-request work and the fixed time outside the model,
    FRD §21.15.8): the device class's own, else the slowest measured host of the same device type (``estimated``)."""
    entries = load(path).get("request_path", {})
    names = set(class_aliases(device_class))
    for key, e in entries.items():
        if e["device_type"] == device_type and names & set(class_aliases(e["device_class"])):
            return {**e, "key": key}, CALIBRATED
    same = [(k, e) for k, e in entries.items() if e["device_type"] == device_type] or list(entries.items())
    if not same:
        return None, ESTIMATED
    key, worst = max(same, key=lambda kv: (kv[1]["h0_ms"] + kv[1]["h_input_us"] / 1e3, kv[1]["net_ms"]))
    return {**worst, "key": key}, ESTIMATED


def time_entry(device_class: str, architecture: str, device_type: str, precision: str, family: str,
               path: str = _PATH) -> Tuple[Optional[TimeEntry], str]:
    entries = [e for e in time_entries(path) if e.device_type == device_type and e.precision == precision]
    names = set(class_aliases(device_class))
    for e in entries:
        if names & set(class_aliases(e.device_class)) and e.family == family:
            return e, CALIBRATED
    same_arch = [e for e in entries if e.family == family and architecture and e.architecture == architecture.upper()]
    if same_arch:
        return min(same_arch, key=lambda e: e.eff), SAME_ARCHITECTURE
    same_family = [e for e in entries if e.family == family]
    if same_family:
        worst = min(same_family, key=lambda e: e.eff)
        floor = max(same_family, key=lambda e: e.floor_b_ms)
        return TimeEntry(**{**worst.scaled(ESTIMATE_FACTOR).__dict__, "floor_a_ms": floor.floor_a_ms,
                            "floor_b_ms": floor.floor_b_ms}), ESTIMATED
    here = [e for e in entries if names & set(class_aliases(e.device_class))] or entries
    if here:
        worst = min(here, key=lambda e: e.eff)
        floor = max(here, key=lambda e: e.floor_b_ms)
        return TimeEntry(**{**worst.scaled(ESTIMATE_FACTOR).__dict__, "family": family,
                            "floor_a_ms": floor.floor_a_ms, "floor_b_ms": floor.floor_b_ms}), ESTIMATED
    return None, ESTIMATED

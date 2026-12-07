"""Sizing Bud-Decision-Runtime replicas for decision-only models (Bud spec 031 DM4, FRD §5.16.3, CONTRACTS C10.1).

The runtime serves encoder decision models (Laya, Julia, GLiNER) and Kev on CUDA and CPU; from runtime 0.2.0 any model
of its catalog (DM5, FRD §5.18.6): ``facts_from_catalog`` builds the facts from the model's catalog entry. This package answers "what
does this checkpoint cost on this device": its precision there, its throughput, how many calls one replica holds within
a call-latency target, and its memory terms. It holds no Bud service logic.
"""

from .calibration import CALIBRATED, ESTIMATED, SAME_ARCHITECTURE, SAME_BACKBONE, runtime_version
from .families import (
    FAMILIES,
    NOT_SIZED,
    DecisionFacts,
    FamilyError,
    detect,
    LAYOUTS,
    facts,
    facts_from_catalog,
    facts_from_configs,
)
from .plan import DecisionPlan, admission_limits, call_work, cpu_threads, rows_per_call, size
from .precision import FLOAT32, HALF16, MIXED16, choose

__all__ = [
    "CALIBRATED",
    "ESTIMATED",
    "FAMILIES",
    "FLOAT32",
    "HALF16",
    "MIXED16",
    "NOT_SIZED",
    "SAME_ARCHITECTURE",
    "SAME_BACKBONE",
    "LAYOUTS",
    "DecisionFacts",
    "DecisionPlan",
    "FamilyError",
    "admission_limits",
    "call_work",
    "choose",
    "cpu_threads",
    "detect",
    "facts",
    "facts_from_catalog",
    "facts_from_configs",
    "rows_per_call",
    "runtime_version",
    "size",
]

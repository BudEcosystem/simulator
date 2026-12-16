"""Sizing LatentBud replicas for embedding, rerank and classify models (Bud FRD-027 §21.15).

``facts`` reads what a checkpoint costs from its ``config.json``; ``size`` turns a workload (input lengths, inputs per
request, clients, a p95 target) into the engine's limits, its device and host memory, and its latency and capacity on a
device, with constants measured by E0 (``calibration.json``, ``tools/latentbud_calibration.py``).
"""

from .calibration import CALIBRATED, ESTIMATED, SAME_ARCHITECTURE
from .facts import CLASSIFY, EMBED, FAMILY_OF_TYPE, RERANK, EmbeddingFacts, FactsError, from_config, from_dir, task_of
from .plan import LatentBudPlan, admission_threads, attention_path, size, tokenizer_copy_bytes

__all__ = [
    "CALIBRATED", "CLASSIFY", "EMBED", "ESTIMATED", "FAMILY_OF_TYPE", "RERANK", "SAME_ARCHITECTURE",
    "EmbeddingFacts", "FactsError", "LatentBudPlan", "admission_threads", "attention_path", "from_config",
    "from_dir", "size", "task_of", "tokenizer_copy_bytes",
]

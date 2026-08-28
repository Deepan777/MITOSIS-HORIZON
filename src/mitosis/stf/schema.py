"""Structural Trace Format (STF) -- the single schema every agent-harness
trace, real or synthetic, must conform to. Defined once here; the BigQuery
loader, the local SQLite dev backend, and the synthetic generator all target
this schema so nothing downstream (EO training, plasticity stats) needs to
know which backend produced a given record.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class STFRecord:
    run_id: str
    node_id: int
    parent_id: int | None
    role: str
    model_class: str
    prompt_sha: str
    ctx_embedding: tuple[float, ...]
    tok_in: int
    tok_out: int
    tool_id: str | None
    tool_latency_ms: float
    side_effect_class: str
    wall_start: float
    wall_end: float
    node_energy_j: float | None
    energy_source: str  # "measured" | "estimated" | "unavailable" -- NEVER blank
    is_synthetic: bool  # True for scaffolding/pipeline-test data. MUST be
                         # checked by any script computing M0 gate statistics
                         # -- a real gate verdict must filter is_synthetic=False.

    def to_row(self) -> dict:
        d = asdict(self)
        d["ctx_embedding"] = list(d["ctx_embedding"])
        return d


BQ_SCHEMA = [
    {"name": "run_id", "type": "STRING", "mode": "REQUIRED"},
    {"name": "node_id", "type": "INT64", "mode": "REQUIRED"},
    {"name": "parent_id", "type": "INT64", "mode": "NULLABLE"},
    {"name": "role", "type": "STRING", "mode": "REQUIRED"},
    {"name": "model_class", "type": "STRING", "mode": "REQUIRED"},
    {"name": "prompt_sha", "type": "STRING", "mode": "REQUIRED"},
    {"name": "ctx_embedding", "type": "FLOAT64", "mode": "REPEATED"},
    {"name": "tok_in", "type": "INT64", "mode": "REQUIRED"},
    {"name": "tok_out", "type": "INT64", "mode": "REQUIRED"},
    {"name": "tool_id", "type": "STRING", "mode": "NULLABLE"},
    {"name": "tool_latency_ms", "type": "FLOAT64", "mode": "REQUIRED"},
    {"name": "side_effect_class", "type": "STRING", "mode": "REQUIRED"},
    {"name": "wall_start", "type": "FLOAT64", "mode": "REQUIRED"},
    {"name": "wall_end", "type": "FLOAT64", "mode": "REQUIRED"},
    {"name": "node_energy_j", "type": "FLOAT64", "mode": "NULLABLE"},
    {"name": "energy_source", "type": "STRING", "mode": "REQUIRED"},
    {"name": "is_synthetic", "type": "BOOL", "mode": "REQUIRED"},
]

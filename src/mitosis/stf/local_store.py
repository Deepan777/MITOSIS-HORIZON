"""SQLite-backed local STF store -- same logical schema as BigQuery
(schema.py's BQ_SCHEMA), used for local development and for this sandbox's
$0 pipeline testing. scripts/ has a loader that copies from here into
BigQuery once real GCP credentials are available; swapping the backend
never changes STFRecord or downstream consumers.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mitosis.stf.schema import STFRecord

_DDL = """
CREATE TABLE IF NOT EXISTS stf_records (
    run_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    parent_id INTEGER,
    role TEXT NOT NULL,
    model_class TEXT NOT NULL,
    prompt_sha TEXT NOT NULL,
    ctx_embedding TEXT NOT NULL,
    tok_in INTEGER NOT NULL,
    tok_out INTEGER NOT NULL,
    tool_id TEXT,
    tool_latency_ms REAL NOT NULL,
    side_effect_class TEXT NOT NULL,
    wall_start REAL NOT NULL,
    wall_end REAL NOT NULL,
    node_energy_j REAL,
    energy_source TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL,
    PRIMARY KEY (run_id, node_id)
);
"""


class LocalSTFStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(_DDL)
        self._conn.commit()

    def write(self, records: list[STFRecord]) -> None:
        rows = [
            (
                r.run_id, r.node_id, r.parent_id, r.role, r.model_class, r.prompt_sha,
                json.dumps(list(r.ctx_embedding)), r.tok_in, r.tok_out, r.tool_id,
                r.tool_latency_ms, r.side_effect_class, r.wall_start, r.wall_end,
                r.node_energy_j, r.energy_source, int(r.is_synthetic),
            )
            for r in records
        ]
        self._conn.executemany(
            "INSERT OR REPLACE INTO stf_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self._conn.commit()

    def read_all(self, *, include_synthetic: bool = False) -> list[STFRecord]:
        cur = self._conn.execute("SELECT * FROM stf_records")
        cols = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            d = dict(zip(cols, row))
            if not include_synthetic and d["is_synthetic"]:
                continue
            d["ctx_embedding"] = tuple(json.loads(d["ctx_embedding"]))
            d["is_synthetic"] = bool(d["is_synthetic"])
            out.append(STFRecord(**d))
        return out

    def n_records(self, *, include_synthetic: bool = True) -> int:
        if include_synthetic:
            return self._conn.execute("SELECT COUNT(*) FROM stf_records").fetchone()[0]
        return self._conn.execute("SELECT COUNT(*) FROM stf_records WHERE is_synthetic=0").fetchone()[0]

    def close(self) -> None:
        self._conn.close()

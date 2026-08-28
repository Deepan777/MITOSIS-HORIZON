"""Persistent (SQLite-backed) commit DAG log + effect-token store -- the real
mechanism behind Definition 5 (SXO). Two things are load-bearing here and
BOTH are exercised by experiments/e3_sxo_crash:

1. Idempotent-insert effect application: an irrevocable effect is applied via
   `INSERT OR IGNORE ... WHERE token_id = ?` and we check rowcount to learn
   whether THIS call was the one that actually applied it. This is the
   standard real-world idempotency-key pattern and is what makes "exactly
   once despite crash-and-retry" achievable at all -- NOT "never retry",
   which is impossible under crashes, but "retries are safe because applying
   twice is indistinguishable from applying once."
2. True process-restart semantics: callers are expected to close and reopen
   the connection between a simulated crash and its retry (see
   experiments/e3_sxo_crash/run.py) so persistence is actually exercised,
   not just Python object survival.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

_DDL = """
CREATE TABLE IF NOT EXISTS tokens (
    node_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    token_id TEXT NOT NULL,
    PRIMARY KEY (run_id, node_id)
);
CREATE TABLE IF NOT EXISTS applied_effects (
    token_id TEXT PRIMARY KEY,
    node_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    applied_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS executions (
    run_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    semantic_key TEXT NOT NULL,
    output TEXT NOT NULL,
    PRIMARY KEY (run_id, node_id, attempt)
);
CREATE TABLE IF NOT EXISTS commits (
    run_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    semantic_key TEXT NOT NULL,
    output TEXT NOT NULL,
    PRIMARY KEY (run_id, node_id)
);
"""


@dataclass(frozen=True)
class EffectApplication:
    token_id: str
    newly_applied: bool  # False means this call observed a PRIOR application -- a caught duplicate, not a real one


class PersistentCommitLog:
    """One log per SQLite file. Open/close freely -- every write is committed
    immediately (autocommit-per-statement) so a `ControlledCrash` raised
    right after any single call leaves the DB in a well-defined state for
    the next open() to observe, which is the whole point of the harness.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, isolation_level=None)  # autocommit
        self._conn.executescript(_DDL)

    def close(self) -> None:
        self._conn.close()

    # --- token lifecycle -----------------------------------------------
    def issue_token_idempotent(self, run_id: str, node_id: int) -> str:
        """Returns the SAME token_id if called again for the same
        (run_id, node_id) -- issuance itself is idempotent, matching real
        systems where the idempotency key is derived from the request, not
        freshly randomised per attempt.
        """
        row = self._conn.execute(
            "SELECT token_id FROM tokens WHERE run_id=? AND node_id=?", (run_id, node_id)
        ).fetchone()
        if row is not None:
            return row[0]
        token_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO tokens (node_id, run_id, token_id) VALUES (?,?,?)",
            (node_id, run_id, token_id),
        )
        return token_id

    def apply_irrevocable_effect(self, run_id: str, node_id: int, token_id: str, sim_time: float) -> EffectApplication:
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO applied_effects (token_id, node_id, run_id, applied_at) VALUES (?,?,?,?)",
            (token_id, node_id, run_id, sim_time),
        )
        return EffectApplication(token_id=token_id, newly_applied=cur.rowcount == 1)

    def effect_already_applied(self, token_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM applied_effects WHERE token_id=?", (token_id,)).fetchone()
        return row is not None

    # --- execution + commit ---------------------------------------------
    def next_attempt_number(self, run_id: str, node_id: int) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(attempt), -1) + 1 FROM executions WHERE run_id=? AND node_id=?",
            (run_id, node_id),
        ).fetchone()
        return row[0]

    def record_execution(self, run_id: str, node_id: int, attempt: int, key: str, output: str) -> None:
        self._conn.execute(
            "INSERT INTO executions (run_id, node_id, attempt, semantic_key, output) VALUES (?,?,?,?,?)",
            (run_id, node_id, attempt, key, output),
        )

    def commit(self, run_id: str, node_id: int, key: str, output: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO commits (run_id, node_id, semantic_key, output) VALUES (?,?,?,?)",
            (run_id, node_id, key, output),
        )

    def get_commit(self, run_id: str, node_id: int) -> str | None:
        row = self._conn.execute(
            "SELECT output FROM commits WHERE run_id=? AND node_id=?", (run_id, node_id)
        ).fetchone()
        return row[0] if row else None

    def all_executions(self, run_id: str, node_id: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT output FROM executions WHERE run_id=? AND node_id=? ORDER BY attempt",
            (run_id, node_id),
        ).fetchall()
        return [r[0] for r in rows]

    def n_applied_effects(self, run_id: str) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM applied_effects WHERE run_id=?", (run_id,)
        ).fetchone()[0]

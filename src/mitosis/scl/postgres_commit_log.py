"""Postgres-backed commit DAG log -- the production backend for the SXO
protocol (M4), behind the same interface as the SQLite `PersistentCommitLog`.

commit_log.py's docstring promised that swapping the backend "should not
change any test's expectation". This module is that swap, and the crash-
injection suite in experiments/e3_sxo_crash is re-run against it unchanged to
find out whether the promise held.

WHY THIS MATTERS BEYOND ENGINEERING TIDINESS. The SXO correctness argument
rests on one primitive: applying an irrevocable effect is idempotent because
the insert is keyed by an effect token, so a retry after a crash either
inserts (first time) or is ignored (already applied). SQLite gives that via
`INSERT OR IGNORE` under a single-writer file lock. Postgres has to give the
same guarantee under genuine concurrency and MVCC, where `ON CONFLICT DO
NOTHING` is the equivalent primitive. If the guarantee were an artefact of
SQLite's single-writer serialisation rather than of the protocol, this is the
backend where that would show up.

Dialect differences that are load-bearing, not cosmetic:
  - `INSERT OR IGNORE`  -> `INSERT ... ON CONFLICT DO NOTHING`
  - `INSERT OR REPLACE` -> `INSERT ... ON CONFLICT (...) DO UPDATE`
  - `?` placeholders    -> `%s`
  - autocommit is set explicitly, because the crash harness depends on every
    write being durable the instant it returns; a transaction left open would
    make a simulated crash roll back work that the SQLite backend had already
    persisted, and the two backends would then not be testing the same thing.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass

from mitosis.scl.commit_log import EffectApplication

_DDL = [
    """CREATE TABLE IF NOT EXISTS tokens (
        node_id BIGINT NOT NULL,
        run_id TEXT NOT NULL,
        token_id TEXT NOT NULL,
        PRIMARY KEY (run_id, node_id))""",
    """CREATE TABLE IF NOT EXISTS applied_effects (
        token_id TEXT PRIMARY KEY,
        node_id BIGINT NOT NULL,
        run_id TEXT NOT NULL,
        applied_at DOUBLE PRECISION NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS executions (
        run_id TEXT NOT NULL,
        node_id BIGINT NOT NULL,
        attempt BIGINT NOT NULL,
        semantic_key TEXT NOT NULL,
        output TEXT NOT NULL,
        PRIMARY KEY (run_id, node_id, attempt))""",
    """CREATE TABLE IF NOT EXISTS commits (
        run_id TEXT NOT NULL,
        node_id BIGINT NOT NULL,
        semantic_key TEXT NOT NULL,
        output TEXT NOT NULL,
        PRIMARY KEY (run_id, node_id))""",
]


def dsn_from_env() -> str:
    """Reads the connection string from the environment.

    No default that points anywhere real: a hardcoded fallback DSN is how a
    test suite ends up silently writing to whatever database happens to be
    listening, and the crash suite's results would then describe an unknown
    system.
    """
    dsn = os.environ.get("MITOSIS_PG_DSN")
    if not dsn:
        raise RuntimeError(
            "MITOSIS_PG_DSN is not set. Refusing to guess a database -- point it at "
            "the in-cluster Postgres explicitly, e.g. "
            "postgresql://mitosis:...@mitosis-postgres:5432/mitosis"
        )
    return dsn


class PostgresCommitLog:
    """Same surface as PersistentCommitLog. Open/close freely; every write is
    durable on return.
    """

    def __init__(self, dsn: str | None = None) -> None:
        import psycopg  # deferred: the SQLite path must stay importable without it

        self.dsn = dsn or dsn_from_env()
        self._conn = psycopg.connect(self.dsn, autocommit=True)
        with self._conn.cursor() as cur:
            for stmt in _DDL:
                cur.execute(stmt)

    def close(self) -> None:
        self._conn.close()

    # --- token lifecycle -----------------------------------------------

    def issue_token_idempotent(self, run_id: str, node_id: int) -> str:
        with self._conn.cursor() as cur:
            cur.execute("SELECT token_id FROM tokens WHERE run_id=%s AND node_id=%s",
                        (run_id, node_id))
            row = cur.fetchone()
            if row is not None:
                return row[0]
            token_id = str(uuid.uuid4())
            # ON CONFLICT DO NOTHING closes the race between the SELECT above
            # and this INSERT: under MVCC a concurrent issuer may have inserted
            # in between, and issuance must stay idempotent regardless.
            cur.execute(
                "INSERT INTO tokens (node_id, run_id, token_id) VALUES (%s,%s,%s) "
                "ON CONFLICT (run_id, node_id) DO NOTHING",
                (node_id, run_id, token_id))
            if cur.rowcount == 0:
                cur.execute("SELECT token_id FROM tokens WHERE run_id=%s AND node_id=%s",
                            (run_id, node_id))
                return cur.fetchone()[0]
            return token_id

    def apply_irrevocable_effect(self, run_id: str, node_id: int, token_id: str,
                                 sim_time: float) -> EffectApplication:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO applied_effects (token_id, node_id, run_id, applied_at) "
                "VALUES (%s,%s,%s,%s) ON CONFLICT (token_id) DO NOTHING",
                (token_id, node_id, run_id, sim_time))
            # rowcount == 1 means THIS call applied it; 0 means a prior call did.
            # That distinction is the entire exactly-once guarantee.
            return EffectApplication(token_id=token_id, newly_applied=cur.rowcount == 1)

    def effect_already_applied(self, token_id: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute("SELECT 1 FROM applied_effects WHERE token_id=%s", (token_id,))
            return cur.fetchone() is not None

    # --- execution + commit ---------------------------------------------

    def next_attempt_number(self, run_id: str, node_id: int) -> int:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(attempt), -1) + 1 FROM executions WHERE run_id=%s AND node_id=%s",
                (run_id, node_id))
            return int(cur.fetchone()[0])

    def record_execution(self, run_id: str, node_id: int, attempt: int, key: str, output: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO executions (run_id, node_id, attempt, semantic_key, output) "
                "VALUES (%s,%s,%s,%s,%s)", (run_id, node_id, attempt, key, output))

    def commit(self, run_id: str, node_id: int, key: str, output: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO commits (run_id, node_id, semantic_key, output) VALUES (%s,%s,%s,%s) "
                "ON CONFLICT (run_id, node_id) DO UPDATE SET semantic_key=EXCLUDED.semantic_key, "
                "output=EXCLUDED.output",
                (run_id, node_id, key, output))

    def get_commit(self, run_id: str, node_id: int) -> str | None:
        with self._conn.cursor() as cur:
            cur.execute("SELECT output FROM commits WHERE run_id=%s AND node_id=%s",
                        (run_id, node_id))
            row = cur.fetchone()
            return row[0] if row else None

    def all_executions(self, run_id: str, node_id: int) -> list[str]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT output FROM executions WHERE run_id=%s AND node_id=%s ORDER BY attempt",
                (run_id, node_id))
            return [r[0] for r in cur.fetchall()]

    def n_applied_effects(self, run_id: str) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM applied_effects WHERE run_id=%s", (run_id,))
            return int(cur.fetchone()[0])

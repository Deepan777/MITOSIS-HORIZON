"""The commit protocol itself: ties semantic_key + PersistentCommitLog into
the sequence a real node execution follows, with named crash points so
experiments/e3_sxo_crash can inject a crash at every phase boundary.

Phase order (each is a named crash_point that can be requested):
  before_token -> [issue token if irrevocable] -> after_token ->
  [run executor] -> after_exec -> [record execution] -> after_record ->
  [apply irrevocable effect if any] -> after_effect -> [commit] -> done

Idempotent short-circuit: if `node_id` is already committed in THIS run_id,
execute_with_commit_protocol returns the committed value immediately without
re-running the executor at all -- this is what makes retries after a
LATE-phase crash cheap and side-effect-free.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mitosis.scl.commit_log import PersistentCommitLog
from mitosis.scl.semantic_key import semantic_key


class ControlledCrash(Exception):
    """Raised by the harness at a chosen phase boundary. Not a real error --
    the whole point is that the log is left in a well-defined state when
    this fires, and the NEXT call (after closing/reopening the connection)
    must recover correctly from exactly that state.
    """

    def __init__(self, phase: str):
        super().__init__(f"controlled crash at phase: {phase}")
        self.phase = phase


CRASH_POINTS = ("before_token", "after_token", "after_exec", "after_record", "after_effect")


@dataclass
class ExecutionResult:
    output: str
    was_idempotent_shortcircuit: bool
    effect_newly_applied: bool | None  # None if node has no irrevocable effect


def execute_with_commit_protocol(
    log: PersistentCommitLog,
    run_id: str,
    node_id: int,
    role: str,
    side_effect_class: str,
    executor_fn: Callable[[int], str],
    crash_point: str | None = None,
    sim_time: float = 0.0,
) -> ExecutionResult:
    existing = log.get_commit(run_id, node_id)
    if existing is not None:
        return ExecutionResult(output=existing, was_idempotent_shortcircuit=True, effect_newly_applied=None)

    if crash_point == "before_token":
        raise ControlledCrash("before_token")

    token_id = None
    if side_effect_class == "irrevocable":
        token_id = log.issue_token_idempotent(run_id, node_id)

    if crash_point == "after_token":
        raise ControlledCrash("after_token")

    attempt = log.next_attempt_number(run_id, node_id)
    output = executor_fn(attempt)

    if crash_point == "after_exec":
        raise ControlledCrash("after_exec")

    key = semantic_key(role, {"node_id": node_id})
    log.record_execution(run_id, node_id, attempt, key, output)

    if crash_point == "after_record":
        raise ControlledCrash("after_record")

    effect_newly_applied = None
    if token_id is not None:
        app = log.apply_irrevocable_effect(run_id, node_id, token_id, sim_time)
        effect_newly_applied = app.newly_applied

    if crash_point == "after_effect":
        raise ControlledCrash("after_effect")

    log.commit(run_id, node_id, key, output)
    return ExecutionResult(output=output, was_idempotent_shortcircuit=False, effect_newly_applied=effect_newly_applied)

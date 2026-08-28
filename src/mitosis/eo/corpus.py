"""Turns an STF corpus into (parent context -> observed expansion) training
pairs for the Expansion Oracle (M2).

The STF schema records a flat list of nodes with parent pointers. The EO needs
the opposite view: for each node that COMPLETED, what fragment did it emit?
That is exactly the empirical expansion kernel kappa from Definition 1, read
off real traces instead of assumed.

Role vocabulary note: the M0 harness emits roles
{planner, worker, tool, verifier, aggregator}, while model/types.py's Role enum
predates it and uses {PLANNER, RETRIEVER, CODER, VERIFIER, TOOL_CALL, REDUCER,
ROOT}. The mapping below is explicit rather than implicit so that nothing
silently coerces an unknown role into a plausible-looking one -- an unmapped
role raises.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from mitosis.model.types import Role

# Harness role string -> Role enum. Deliberately total and explicit.
ROLE_MAP: dict[str, Role] = {
    "planner": Role.PLANNER,
    "worker": Role.CODER,
    "tool": Role.TOOL_CALL,
    "verifier": Role.VERIFIER,
    "aggregator": Role.REDUCER,
    "root": Role.ROOT,
}


@dataclass(frozen=True)
class ExpansionExample:
    """One observed (context, expansion) pair.

    `child_roles` and `child_model_classes` are the observed fragment: what the
    parent ACTUALLY spawned. `n_children` is len(child_roles) and is the
    quantity H(v) is computed over.
    """

    run_id: str
    node_id: int
    role: Role
    model_class: str
    depth: int
    tok_in: int
    tok_out: int
    child_roles: tuple[Role, ...]
    child_model_classes: tuple[str, ...]

    @property
    def n_children(self) -> int:
        return len(self.child_roles)

    @property
    def fragment_key(self) -> tuple:
        """The label the predictor tries to predict: the child multiset as an
        order-insensitive (role, model_class) tuple. Order-insensitive because
        a fragment is a set of spawned nodes, not a sequence -- treating two
        orderings of the same children as different labels would inflate the
        label space and understate the predictor's accuracy.
        """
        return tuple(sorted((r.value, m) for r, m in
                            zip(self.child_roles, self.child_model_classes)))


def load_expansions(db_paths: list[str | Path], *, include_synthetic: bool = False
                    ) -> list[ExpansionExample]:
    """Reads one or more STF stores and returns every observed expansion.

    Refuses synthetic records by default, for the same reason
    compute_plasticity_stats.py does: an oracle trained on the parametric
    kernel would be learning the simulator, not agent behaviour, and its
    measured epsilon/delta would be meaningless for Theorem 2.
    """
    out: list[ExpansionExample] = []
    for p in db_paths:
        path = Path(p)
        if not path.exists():
            continue
        con = sqlite3.connect(path)
        rows = con.execute(
            "SELECT run_id, node_id, parent_id, role, model_class, tok_in, tok_out,"
            " is_synthetic FROM stf_records"
        ).fetchall()
        con.close()

        if not include_synthetic:
            rows = [r for r in rows if not r[7]]
        if not rows:
            continue

        by_run: dict[str, list] = defaultdict(list)
        for r in rows:
            by_run[r[0]].append(r)

        for run_id, recs in by_run.items():
            by_id = {r[1]: r for r in recs}
            children: dict[int, list] = defaultdict(list)
            for r in recs:
                if r[2] is not None:
                    children[r[2]].append(r)

            # Depth by BFS from roots, so the predictor can condition on how
            # deep in the workflow a node sits -- expansion behaviour is not
            # depth-invariant (a depth-cap forces acceptance near the bottom).
            roots = [r[1] for r in recs if r[2] is None]
            depth_of = {rid: 0 for rid in roots}
            frontier = list(roots)
            while frontier:
                nxt = []
                for nid in frontier:
                    for c in children.get(nid, []):
                        depth_of[c[1]] = depth_of[nid] + 1
                        nxt.append(c[1])
                frontier = nxt

            for r in recs:
                role_s = r[3]
                if role_s not in ROLE_MAP:
                    raise ValueError(
                        f"unmapped role {role_s!r} in {path}; add it to ROLE_MAP "
                        "rather than letting it fall through to a default"
                    )
                kids = children.get(r[1], [])
                out.append(ExpansionExample(
                    run_id=run_id,
                    node_id=r[1],
                    role=ROLE_MAP[role_s],
                    model_class=r[4],
                    depth=depth_of.get(r[1], 0),
                    tok_in=r[5],
                    tok_out=r[6],
                    child_roles=tuple(ROLE_MAP[k[3]] for k in kids),
                    child_model_classes=tuple(k[4] for k in kids),
                ))
    return out


def split_by_workflow(examples: list[ExpansionExample], *, fracs=(0.5, 0.25, 0.25),
                      seed: int = 0) -> tuple[list, list, list]:
    """Train/calibration/test split at the WORKFLOW level, never the node level.

    Nodes within one workflow share a task, a model and a parent chain, so a
    node-level split would put siblings on both sides and leak. Conformal
    coverage guarantees assume exchangeable calibration and test draws;
    splitting by workflow is what makes that assumption defensible here.
    """
    import random

    run_ids = sorted({e.run_id for e in examples})
    random.Random(seed).shuffle(run_ids)
    n = len(run_ids)
    n_tr = int(n * fracs[0])
    n_cal = int(n * fracs[1])
    tr = set(run_ids[:n_tr])
    cal = set(run_ids[n_tr:n_tr + n_cal])
    te = set(run_ids[n_tr + n_cal:])
    return (
        [e for e in examples if e.run_id in tr],
        [e for e in examples if e.run_id in cal],
        [e for e in examples if e.run_id in te],
    )

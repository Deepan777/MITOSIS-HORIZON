#!/usr/bin/env python3
"""X10: how often is an irreversible effect applied twice, or wrongly suppressed?

The effect (sending a message) lives in a service with its own database, not in
the commit log, so a crash can fall between the effect and its record. A retry
writes the message again with a language model, so its wording changes. The
messages are real: five independent samples per finished workflow (e17).

  identity  node      token of the logical node (run, node), as implemented
            exact     hash of the message
            simhashB  B-bit SimHash of the message's character trigrams
  service   dedupes   honours an idempotency key
            plain     does not
Usage: run.py <directory with families-*.jsonl>
"""
import glob
import hashlib
import itertools
import json
import os
import sqlite3
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parents[1])]
import numpy as np

from analysis.manifest import write_manifest
from mitosis.scl.commit_log import PersistentCommitLog
from mitosis.scl.lsh_key import SimHashKeyer

CRASHES = ("none", "before_effect", "after_effect", "after_record")
BITS = (4, 8, 16, 64)


def trigrams(text, dim=512):
    t, v = " ".join(text.lower().split()), np.zeros(dim)
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % dim] += 1
    return v


class Service:
    """The outside world: every accepted request is an effect that cannot be undone."""

    def __init__(self, path, dedupes):
        self.db, self.dedupes = sqlite3.connect(path), dedupes
        self.db.execute("create table if not exists sent (key text, body text)")

    def send(self, key, body):
        if self.dedupes and self.db.execute("select 1 from sent where key=?", (key,)).fetchone():
            return
        self.db.execute("insert into sent values (?,?)", (key, body))
        self.db.commit()

    def count(self):
        return self.db.execute("select count(*) from sent").fetchone()[0]


def attempt(folder, run, node, text, key_of, dedupes, crash):
    """One execution of an irrevocable node; returns early at the crash point. Everything is reopened each time."""
    log, svc = PersistentCommitLog(folder / "log.db"), Service(folder / "service.db", dedupes)
    try:
        if log.get_commit(run, node) is not None:
            return
        token = log.issue_token_idempotent(run, node)
        key = key_of(text) if key_of else token
        if log.effect_already_applied(token):
            return
        if crash == "before_effect":
            return
        svc.send(key, text)
        if crash == "after_effect":
            return
        log.apply_irrevocable_effect(run, node, token, 0.0)
        if crash == "after_record":
            return
        log.commit(run, node, key, text)
    finally:
        log.close()
        svc.db.close()


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return [max(0.0, (c - h) / d), min(1.0, (c + h) / d)]


def main():
    msgs = {}
    for f in sorted(glob.glob(sys.argv[1] + "/families-*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["error"] is None:
                msgs[r["run_id"]] = r["rewrites"]
    vec = {t: trigrams(t) for v in msgs.values() for t in v}
    ident = {"node": None, "exact": lambda t: hashlib.sha256(t.encode()).hexdigest()}
    ident |= {f"simhash{b}": (lambda t, k=SimHashKeyer(n_bits=b): k.key("aggregator", vec[t])) for b in BITS}
    rows = []
    for (name, key_of), dedupes, crash in itertools.product(ident.items(), (True, False), CRASHES):
        n = Counter()
        for wf, v in msgs.items():
            with tempfile.TemporaryDirectory() as d:
                attempt(Path(d), wf, 0, v[0], key_of, dedupes, crash)
                attempt(Path(d), wf, 0, v[1], key_of, dedupes, "none")
                s = Service(Path(d) / "service.db", dedupes)
                n[s.count()] += 1
                s.db.close()
        rows.append({"identity": name, "service": "dedupes" if dedupes else "plain", "crash": crash, "n": len(msgs), "twice": n[2], "never": n[0]})
    # key level, over all pairs of rewordings and all pairs of different messages
    pairs = []
    for name, key_of in ident.items():
        if key_of:
            k = {t: key_of(t) for t in vec}
            same = [(a, b) for v in msgs.values() for a, b in itertools.combinations(v, 2)]
            miss = sum(k[a] != k[b] for a, b in same)
            first = [v[0] for v in msgs.values()]
            other = list(itertools.combinations(first, 2))
            merged = sum(k[a] == k[b] for a, b in other)
            pairs.append({"identity": name, "rewordings": len(same), "missed": miss, "missed_ci": wilson(miss, len(same)),
                          "different": len(other), "merged": merged, "merged_ci": wilson(merged, len(other))})
    # a planner that re-plans creates a new node for the same action
    n = 0
    for wf, v in msgs.items():
        with tempfile.TemporaryDirectory() as d:
            attempt(Path(d), wf, 0, v[0], None, True, "after_effect")
            attempt(Path(d), wf, 1, v[1], None, True, "none")
            s = Service(Path(d) / "service.db", True)
            n += s.count() == 2
            s.db.close()
    out = {"messages": len(msgs), "identical_rewordings": sum(a == b for v in msgs.values() for a, b in itertools.combinations(v, 2)),
           "protocol": rows, "keys": pairs, "replanned_new_node_twice": n}
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    write_manifest(HERE, experiment="e16_effect_identity", params={"crashes": CRASHES, "bits": BITS, "messages": len(msgs)})
    for r in rows:
        if r["twice"] or r["never"] or r["identity"] == "node":
            print(r)
    for r in pairs:
        print(r)
    print("re-planned under a new node:", n, "of", len(msgs), "applied twice")


if __name__ == "__main__":
    main()

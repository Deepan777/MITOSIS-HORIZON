#!/usr/bin/env python3
"""Rows of the table of effect identities (supplement), from summary.json. Usage: tables.py OUTDIR"""
import json
import sys
from pathlib import Path

X = json.loads((Path(__file__).resolve().parent / "summary.json").read_text())
P = {(r["identity"], r["service"], r["crash"]): r["twice"] for r in X["protocol"]}
K = {r["identity"]: r for r in X["keys"]}
NAME = {"node": "Logical node", "exact": "Exact hash"} | {f"simhash{b}": f"Similarity hash, {b} bits" for b in (4, 8, 16, 64)}
rows = []
for k, name in NAME.items():
    assert not any(P[k, s, c] for s in ("dedupes", "plain") for c in ("none", "before_effect", "after_record"))
    q = K.get(k)
    rows.append(f"{name} & {P[k, 'dedupes', 'after_effect']} & {P[k, 'plain', 'after_effect']} & "
                + (f"{100 * q['missed'] / q['rewordings']:.1f} & {100 * q['merged'] / q['different']:.1f}" if q else "-- & --") + r" \\")
Path(sys.argv[1], "s_identity.tex").write_text("% generated from e16_effect_identity/summary.json\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")

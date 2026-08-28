"""Semantic keys: canonicalise inputs then hash. A real deployment (M4 in the
prompt pack) uses SimHash over an embedding bucket so near-duplicate inputs
within radius sigma collide; this is a simplified but real stand-in --
canonical-JSON + SHA256 -- documented here as an intentional simplification,
not a placeholder. It is exact-match-only (no near-duplicate collision),
which is a strictly SAFER (never over-collides) approximation for testing
the commit protocol itself; swap in real LSH before claiming the sigma-radius
coupling described in Definition 4 / M4.1 of the prompt pack.
"""
from __future__ import annotations

import hashlib
import json


def canonicalise(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def semantic_key(role: str, canonical_inputs: object) -> str:
    payload = f"{role}::{canonicalise(canonical_inputs)}"
    return hashlib.sha256(payload.encode()).hexdigest()

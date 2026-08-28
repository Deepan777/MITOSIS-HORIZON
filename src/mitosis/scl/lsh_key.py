"""SimHash semantic keys: near-duplicate inputs within radius sigma collide.

This is the swap `scl/semantic_key.py` and THREATS_TO_VALIDITY #4 both say is
required before the sigma-radius coupling of Definition 4 / M4.1 can be
claimed:

    "swap in real LSH before claiming the sigma-radius coupling described in
     Definition 4 / M4.1"

WHAT THE EXACT-MATCH KEY COULD AND COULD NOT DO. canonical-JSON + SHA256 is a
SAFE approximation: it never over-collides, so the commit protocol could be
tested with no risk of two genuinely different executions being treated as
one. What it cannot do is UNDER-collide gracefully -- two executions that
differ by floating-point noise get different keys, so sigma-equivalent
retries are not recognised as the same work and the deduplication the theory
promises never fires. Exact-match therefore tests correctness but cannot
demonstrate the mechanism.

SimHash fixes that direction at a price that must be stated: it CAN
over-collide. Two inputs further apart than sigma may still land on the same
key. The collision probability for random hyperplane LSH is

    P(same bit) = 1 - theta/pi        where theta is the angle between vectors

so over `n_bits` independent planes, P(identical key) = (1 - theta/pi)^n_bits.
That is a smooth function of angle, NOT a hard cutoff at sigma -- which means
"radius sigma" is a probabilistic statement, and any claim built on it has to
be phrased that way. `collision_probability()` below returns that number so a
caller can report it instead of implying a guarantee.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from mitosis.scl.semantic_key import canonicalise


def _planes(n_bits: int, dim: int, seed: int) -> np.ndarray:
    """Deterministic random hyperplanes.

    Seeded and regenerated rather than stored: the key must be reproducible
    across processes and machines, and a key that depended on unseeded
    randomness would make the same input hash differently on every node --
    silently destroying every dedup opportunity in a distributed system.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_bits, dim))


@dataclass(frozen=True)
class SimHashKeyer:
    n_bits: int = 64
    seed: int = 0

    def bits(self, embedding: tuple[float, ...] | np.ndarray) -> int:
        v = np.asarray(embedding, dtype=float)
        if v.ndim != 1 or v.size == 0:
            raise ValueError("embedding must be a non-empty 1-D vector")
        planes = _planes(self.n_bits, v.size, self.seed)
        out = 0
        for i, p in enumerate(planes):
            if float(np.dot(p, v)) >= 0.0:
                out |= (1 << i)
        return out

    def key(self, role: str, embedding, canonical_inputs: object = None) -> str:
        """The semantic key.

        `role` is included verbatim, NOT hashed into the LSH bits: two nodes
        with near-identical context but different roles are different work,
        and letting them collide would be a correctness bug rather than a
        useful deduplication.
        """
        b = self.bits(embedding)
        payload = f"{role}::simhash{self.n_bits}::{b:x}"
        if canonical_inputs is not None:
            payload += "::" + canonicalise(canonical_inputs)
        return hashlib.sha256(payload.encode()).hexdigest()

    def hamming(self, a, b) -> int:
        return bin(self.bits(a) ^ self.bits(b)).count("1")

    def collision_probability(self, a, b) -> float:
        """P(identical SimHash key) for two vectors, from the angle between them.

        Reported rather than hidden because the sigma-radius property is
        PROBABILISTIC: there is no angle at which collision becomes impossible,
        only one at which it becomes unlikely. A paper claiming "inputs within
        sigma collide" must quote this curve, not assert a threshold.
        """
        va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na == 0 or nb == 0:
            raise ValueError("cannot compute an angle against a zero vector")
        cos = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
        theta = math.acos(cos)
        return (1.0 - theta / math.pi) ** self.n_bits

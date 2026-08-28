"""Synthetic conformal structural predictor with EXACTLY controllable
miscoverage delta and calibration error epsilon.

This stands in for the real Expansion Oracle (M2, a trained GNN + a real
weighted/non-exchangeable conformal wrapper) so that experiments/
e2_epsilon_sweep can trace Theorem 2's envelope directly, by construction,
before any model is trained. Once M2 exists, swap this out for
eo/conformal.py behind the same Predictor protocol -- the scheduler code
(HorizonScheduler) must not change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from mitosis.model.types import Fragment, NodeLabel, ProcessingDemand, Role, SideEffectClass


@dataclass(frozen=True)
class PredictedChild:
    role: Role
    model_class: str
    approx_demand: ProcessingDemand
    probability: float


@dataclass(frozen=True)
class PredictionSet:
    """C_delta(v): a small set of plausible fragments with per-fragment
    probability, plus whether ground truth actually falls in this set
    (only knowable in simulation, where we have the oracle answer -- used
    for scoring, never available to the scheduler itself).
    """

    children: tuple[PredictedChild, ...]
    covers_truth: bool  # bookkeeping for the coverage report, not used by the scheduler


class Predictor(Protocol):
    def predict(self, parent_label: NodeLabel, true_fragment: Fragment, rng: np.random.Generator) -> PredictionSet: ...


@dataclass
class SyntheticStructuralPredictor:
    """epsilon: probability each predicted child's (model_class) attribute is
    corrupted (swapped for a wrong-but-plausible one) even when the fragment
    IS covered -- this is the calibration-error term in Theorem 2's
    consistency bound (gamma*epsilon*zeta/p_bar).
    delta: probability the prediction set fails to cover the true fragment
    at all -- this is literally conformal miscoverage.
    """

    epsilon: float
    delta: float
    model_classes: tuple[str, ...] = ("edge-sm", "regional-md", "cloud-lg")

    def predict(self, parent_label: NodeLabel, true_fragment: Fragment, rng: np.random.Generator) -> PredictionSet:
        covers = rng.random() >= self.delta
        if not covers or true_fragment.n_children == 0:
            # Miscoverage: emit a plausible-but-wrong single-child guess.
            wrong = PredictedChild(
                role=Role.CODER,
                model_class=str(rng.choice(self.model_classes)),
                approx_demand=ProcessingDemand(tok_in=200, tok_out=100),
                probability=0.5,
            )
            return PredictionSet(children=(wrong,), covers_truth=False)

        children = []
        for lbl in true_fragment.node_labels:
            if rng.random() < self.epsilon:
                model_class = str(rng.choice([m for m in self.model_classes if m != lbl.model_class] or [lbl.model_class]))
            else:
                model_class = lbl.model_class
            children.append(PredictedChild(
                role=lbl.role,
                model_class=model_class,
                approx_demand=lbl.demand,
                probability=1.0 - self.delta,
            ))
        return PredictionSet(children=tuple(children), covers_truth=True)

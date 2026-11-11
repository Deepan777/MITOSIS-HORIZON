"""The real Expansion Oracle (M2): a conditioned empirical expansion model
wrapped in split conformal prediction.

Replaces `sim/predictor.py`'s SyntheticStructuralPredictor behind the same
`Predictor` protocol, so HorizonScheduler does not change (that module's
docstring promises exactly this swap).

WHY NOT A GNN. The trained-GNN design in the original plan assumed a large
trace corpus. M0 produced 3,130 nodes across 213 workflows. Split conformal
prediction over a conditioned empirical distribution has finite-sample
coverage guarantees that hold at this size and require no distributional
assumption; a GNN fitted to 213 workflows would have neither, and its reported
epsilon/delta would be an artefact of overfitting. If a later corpus is large
enough, the conformal wrapper here is unchanged -- only the scorer underneath
it is replaced. That is the upgrade path, not a rewrite.

WHAT THE TWO NUMBERS MEAN (Theorem 2 is stated in terms of both):
  delta   -- miscoverage: how often the true fragment is NOT in the predicted
             set C_delta(v). Controlled by construction via the conformal
             quantile, then VERIFIED empirically on a held-out split.
  epsilon -- calibration error: among predictions that DO cover, how often the
             predicted model_class attribute is wrong. This is the term that
             enters the consistency bound as gamma*epsilon*zeta/p_bar, and it
             is what makes a covering-but-wrong prediction still cost the
             scheduler something.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from mitosis.eo.corpus import ExpansionExample
from mitosis.model.types import Fragment, NodeLabel, ProcessingDemand, Role, SideEffectClass
from mitosis.sim.predictor import PredictedChild, PredictionSet


#: The feature set the deployed oracle conditions on. Named so that an
#: ablation exercises THIS predictor with a restricted key rather than a
#: reimplementation of it -- a separate implementation could differ from the
#: evaluated one in ways the ablation would then silently attribute to the
#: features.
DEFAULT_FEATURES: tuple[str, ...] = ("role", "model_class", "depth")


def context_key(role: Role, model_class: str, depth: int, *, depth_cap: int = 3,
                features: tuple[str, ...] = DEFAULT_FEATURES) -> tuple:
    """The conditioning context.

    Depth is clipped: beyond a couple of levels the sample count per exact
    depth collapses and the estimate becomes noise. Clipping pools the tail
    into one bucket rather than producing confident nonsense from n=1.

    `features` selects which components condition the distribution. The
    default reproduces the deployed key exactly; restricting it is what the
    feature ablation varies. An empty tuple yields a single global context,
    i.e. an unconditioned predictor, which is the ablation's null baseline.
    """
    parts: list = []
    if "role" in features:
        parts.append(role.value)
    if "model_class" in features:
        parts.append(model_class)
    if "depth" in features:
        parts.append(min(depth, depth_cap))
    return tuple(parts)


@dataclass
class ConformalExpansionOracle:
    """Conditioned empirical expansion distribution + split conformal set.

    fit() estimates P(fragment | context) by counting. calibrate() picks the
    score threshold that delivers the requested coverage on a held-out split.
    predict() emits the smallest set whose cumulative mass clears it.
    """

    target_delta: float = 0.1
    depth_cap: int = 3
    #: Restricting this is how the feature ablation (e12) varies the context
    #: while holding the rest of the predictor fixed.
    features: tuple[str, ...] = DEFAULT_FEATURES
    # context -> Counter over fragment_key
    _dist: dict[tuple, Counter] = field(default_factory=dict)
    _global: Counter = field(default_factory=Counter)
    _threshold: float = 1.0
    _fitted: bool = False
    _calibrated: bool = False

    def _ctx(self, role: Role, model_class: str, depth: int) -> tuple:
        return context_key(role, model_class, depth,
                           depth_cap=self.depth_cap, features=self.features)

    # -- training ------------------------------------------------------------

    def fit(self, train: list[ExpansionExample]) -> "ConformalExpansionOracle":
        dist: dict[tuple, Counter] = defaultdict(Counter)
        for e in train:
            dist[self._ctx(e.role, e.model_class, e.depth)][e.fragment_key] += 1
            self._global[e.fragment_key] += 1
        self._dist = dict(dist)
        self._fitted = True
        return self

    def _ranked(self, ctx: tuple) -> list[tuple[tuple, float]]:
        """Candidate fragments for a context, most probable first.

        Falls back to the global distribution for an unseen context. The
        fallback is what keeps coverage honest on contexts the training split
        never showed -- returning an empty set there would silently look like
        perfect precision while actually covering nothing.

        Ties are broken on the fragment key, NOT on insertion order.
        Counter.most_common() orders equal counts by first insertion, which
        here is the order training examples were read, which is the order the
        trace stores were listed on the command line. Coverage and set size are
        insensitive to that ordering, but epsilon is not: it asks whether the
        TOP-ranked candidate names the right model classes, so a tie resolved
        differently changes it. Measured on the published corpus the effect is
        epsilon = 0.2213 against 0.2227 at delta = 0.05 purely from passing the
        same nine stores in a different order. A published number that depends
        on argument order is not reproducible, so the order is made explicit
        here rather than inherited from the filesystem.
        """
        counter = self._dist.get(ctx) or self._global
        total = sum(counter.values())
        if total == 0:
            return []
        ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(k, c / total) for k, c in ordered]

    # -- conformal calibration ----------------------------------------------

    def calibrate(self, cal: list[ExpansionExample]) -> float:
        """Split conformal: threshold = the (1-delta) empirical quantile of the
        nonconformity scores on held-out data.

        Score = 1 - P(true fragment | context); a large score means the model
        found the truth implausible. Taking the (1-delta)(1+1/n) quantile is
        the standard finite-sample correction and is what makes the coverage
        guarantee hold at THIS sample size rather than only asymptotically.
        """
        if not self._fitted:
            raise RuntimeError("fit() before calibrate()")
        scores = []
        for e in cal:
            ctx = self._ctx(e.role, e.model_class, e.depth)
            probs = dict(self._ranked(ctx))
            scores.append(1.0 - probs.get(e.fragment_key, 0.0))
        if not scores:
            raise RuntimeError("empty calibration split")
        n = len(scores)
        q = min(1.0, math.ceil((n + 1) * (1.0 - self.target_delta)) / n)
        self._threshold = float(np.quantile(scores, q, method="higher"))
        self._calibrated = True
        return self._threshold

    # -- prediction ----------------------------------------------------------

    def predict_set(self, role: Role, model_class: str, depth: int) -> list[tuple[tuple, float]]:
        """C_delta(v): every candidate whose score clears the threshold.

        Takes only observable context. It CANNOT see the true fragment -- that
        is the whole point of the split from sim/predictor.py, whose signature
        accepts ground truth because in simulation it is available.
        """
        if not self._calibrated:
            raise RuntimeError("calibrate() before predict")
        ctx = self._ctx(role, model_class, depth)
        ranked = self._ranked(ctx)
        kept = [(k, p) for k, p in ranked if (1.0 - p) <= self._threshold]
        # NEVER return an empty set while any candidate exists.
        #
        # On an unseen context the global fallback's top candidate can still
        # score below the calibrated threshold, filtering everything out. An
        # empty C_delta(v) asserts "no expansion is plausible", which is never
        # true, covers nothing, and would leave the scheduler with nothing to
        # reserve against -- precisely where the oracle is least confident and
        # the scheduler most needs a guess. Falling back to the single most
        # probable candidate can only RAISE coverage, never lower it, so the
        # miscoverage guarantee is unharmed.
        if not kept and ranked:
            kept = [ranked[0]]
        return kept

    # -- Predictor protocol (for HorizonScheduler) ---------------------------

    def predict(self, parent_label: NodeLabel, true_fragment: Fragment,
                rng: np.random.Generator) -> PredictionSet:
        """Protocol-compatible entry point.

        `true_fragment` is used ONLY to fill in covers_truth for scoring, never
        to shape the prediction -- the prediction is computed before it is
        consulted, and the ordering here is deliberate and load-bearing.
        """
        depth = int(parent_label.extra.get("depth", 0))
        pset = self.predict_set(parent_label.role, parent_label.model_class, depth)

        truth_key = tuple(sorted((lbl.role.value, lbl.model_class)
                                 for lbl in true_fragment.node_labels))
        covers = any(k == truth_key for k, _ in pset)

        children: list[PredictedChild] = []
        if pset:
            best_key, best_p = pset[0]
            for role_s, mc in best_key:
                children.append(PredictedChild(
                    role=Role(role_s),
                    model_class=mc,
                    # The oracle predicts STRUCTURE, not token counts. Emitting
                    # a fabricated demand here would put an invented number
                    # into the scheduler's reservation maths, so it emits an
                    # explicitly empty demand and lets the caller supply a
                    # measured one.
                    approx_demand=ProcessingDemand(),
                    probability=best_p,
                ))
        return PredictionSet(children=tuple(children), covers_truth=covers)

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, test: list[ExpansionExample]) -> dict:
        """Measures delta and epsilon on held-out data.

        Both are MEASURED, not assumed: target_delta is what was requested,
        empirical_delta is what the predictor actually delivers, and the gap
        between them is the honest reporting.
        """
        n, miscovered, wrong_class, covered = 0, 0, 0, 0
        set_sizes = []
        for e in test:
            pset = self.predict_set(e.role, e.model_class, e.depth)
            keys = [k for k, _ in pset]
            set_sizes.append(len(keys))
            n += 1
            if e.fragment_key in keys:
                covered += 1
                # epsilon: among covered predictions, is the TOP-ranked
                # candidate's model_class multiset wrong?
                top = keys[0]
                if tuple(sorted(m for _, m in top)) != tuple(sorted(e.child_model_classes)):
                    wrong_class += 1
            else:
                miscovered += 1
        return {
            "n_test": n,
            "target_delta": self.target_delta,
            "empirical_delta": round(miscovered / n, 4) if n else None,
            "empirical_epsilon": round(wrong_class / covered, 4) if covered else None,
            "coverage": round(covered / n, 4) if n else None,
            "mean_set_size": round(float(np.mean(set_sizes)), 3) if set_sizes else None,
            "median_set_size": float(np.median(set_sizes)) if set_sizes else None,
            "threshold": round(self._threshold, 4),
            "n_contexts_learned": len(self._dist),
        }

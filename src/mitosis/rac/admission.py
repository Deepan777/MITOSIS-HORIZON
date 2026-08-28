"""Risk-Aware Capacity control (RAC): admission decisions driven by the TAIL
of residual work W(v), not its mean.

`model/entropy.py` states the requirement this module implements:

    "Residual work W(v) tail index drives RAC's admission control
     (heavy-tailed subtree cost means naive mean-based admission
     under-provisions the tail)."
    "tail index < 2 => infinite-variance regime => mean-based capacity
     planning is unsound; RAC must use the fitted tail, not a sample mean."

WHY THE MEAN IS THE WRONG STATISTIC HERE. A plastic workflow's residual work
is the cost of an entire unexpanded subtree, and subtree sizes compound
multiplicatively -- a node that spawns 4 children each spawning 4 is 16x one
that spawns none. Under a Pareto tail with index alpha <= 2 the variance is
infinite and under alpha <= 1 the MEAN itself is undefined, so a planner that
sizes capacity from a sample mean is estimating a quantity that may not exist.
It will look fine for a long time and then be catastrophically wrong on the
one workflow that matters. M0 measured a Hill tail index of ~3.2 on real
traces, which is finite-variance -- but that is a MEASUREMENT about one
corpus, not a guarantee, so this module refuses to assume it.

The policy: admit against a quantile of the fitted tail, and when the fitted
tail says the mean is meaningless, REFUSE to fall back to the mean rather
than silently producing a number.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mitosis.model.entropy import hill_tail_index, is_heavy_tailed


class UnsoundCapacityPlan(RuntimeError):
    """Raised when a caller asks for a mean-based plan in a regime where the
    mean is not a usable statistic. Deliberately an exception and not a
    warning: a silently-returned number here is exactly the failure mode this
    module exists to prevent.
    """


@dataclass
class AdmissionVerdict:
    admit: bool
    reason: str
    headroom: float | None = None       # capacity units left after admitting
    basis: str = "tail"                 # "tail" | "mean" -- always stated
    tail_index: float | None = None
    quantile_demand: float | None = None


@dataclass
class RiskAwareAdmissionController:
    """Admits work against a tail quantile of observed residual work.

    `safety_quantile` is the fraction of workloads whose demand must fit
    within committed capacity. 0.95 means the plan is sized so that 95% of
    subtrees fit, and the remaining 5% are explicitly acknowledged as
    over-budget rather than assumed away.
    """

    capacity_units: float
    safety_quantile: float = 0.95
    min_samples: int = 20
    _observations: list[float] = field(default_factory=list)
    committed: float = 0.0

    def observe(self, residual_work: float) -> None:
        if residual_work < 0:
            raise ValueError("residual work cannot be negative")
        self._observations.append(float(residual_work))

    # -- tail estimation -----------------------------------------------------

    @property
    def n_observations(self) -> int:
        return len(self._observations)

    def tail_index(self) -> float | None:
        """Hill estimator, or None when there is not enough data.

        None rather than a default: an admission controller that invented a
        tail index from 3 samples would produce confident nonsense, and the
        caller needs to be able to tell "no estimate yet" from "light tail".
        """
        if self.n_observations < self.min_samples:
            return None
        return float(hill_tail_index(np.array(self._observations, dtype=float), k_frac=0.1))

    def demand_quantile(self) -> float | None:
        if self.n_observations < self.min_samples:
            return None
        return float(np.quantile(self._observations, self.safety_quantile))

    # -- planning ------------------------------------------------------------

    def mean_based_plan(self) -> float:
        """Provided ONLY so the ablation ('RAC off') has something concrete to
        be, and so the failure it causes is observable rather than theoretical.

        Refuses in the heavy-tailed regime instead of returning a number that
        model/entropy.py explicitly calls unsound.
        """
        idx = self.tail_index()
        if idx is not None and is_heavy_tailed(idx):
            raise UnsoundCapacityPlan(
                f"tail index {idx:.3f} < 2: infinite-variance regime, the sample mean "
                "is not a sound basis for capacity (model/entropy.py). Use "
                "demand_quantile() instead."
            )
        if not self._observations:
            raise UnsoundCapacityPlan("no observations; refusing to plan from nothing")
        return float(np.mean(self._observations))

    def admit(self, requested: float, *, basis: str = "tail") -> AdmissionVerdict:
        """Decides whether to admit `requested` capacity units.

        With basis="tail" the decision is made against the safety quantile of
        observed demand, so a request is judged by what the TAIL of similar
        work has actually cost, not by its own optimistic estimate.
        """
        idx = self.tail_index()

        if basis == "mean":
            try:
                budgeted = self.mean_based_plan()
            except UnsoundCapacityPlan as e:
                return AdmissionVerdict(admit=False, reason=str(e), basis="mean",
                                        tail_index=idx)
        else:
            q = self.demand_quantile()
            if q is None:
                # Cold start: admit, but say plainly that the basis is absent.
                # Refusing everything until min_samples would make the system
                # unusable at startup; pretending to have a tail estimate would
                # be worse.
                free = self.capacity_units - self.committed
                ok = requested <= free
                return AdmissionVerdict(
                    admit=ok,
                    reason=f"cold start ({self.n_observations}/{self.min_samples} samples); "
                           f"no tail estimate, admitted on free capacity alone",
                    headroom=free - requested if ok else None,
                    basis="insufficient-data", tail_index=None)
            budgeted = max(requested, q)

        free = self.capacity_units - self.committed
        ok = budgeted <= free
        return AdmissionVerdict(
            admit=ok,
            reason=("fits within tail-quantile budget" if ok else
                    f"tail-quantile demand {budgeted:.2f} exceeds free capacity {free:.2f}"),
            headroom=(free - budgeted) if ok else None,
            basis=basis, tail_index=idx,
            quantile_demand=self.demand_quantile(),
        )

    def commit(self, units: float) -> None:
        self.committed += units

    def release(self, units: float) -> None:
        self.committed = max(0.0, self.committed - units)

    def stats(self) -> dict:
        idx = self.tail_index()
        return {
            "capacity_units": self.capacity_units,
            "committed": round(self.committed, 4),
            "n_observations": self.n_observations,
            "tail_index": None if idx is None else round(idx, 4),
            "heavy_tailed": None if idx is None else bool(is_heavy_tailed(idx)),
            "safety_quantile": self.safety_quantile,
            "quantile_demand": (None if self.demand_quantile() is None
                                else round(self.demand_quantile(), 4)),
        }

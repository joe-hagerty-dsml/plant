"""Risk: how long the plant is down, what that costs, and the bad year.

Phase 7. Two modules, and the first one is the reason this package can say
something a replacement-cost table cannot.

- :mod:`plant.risk.downtime` — **outage duration is a procurement fact, not a
  repair time.** A generator step-up transformer costs about $1.9M and has a
  78 to 162 week lead time. A 100 MW plant that loses one without a spare is
  out for well over a year, and the lost revenue is roughly $12.3M against
  $1.9M of equipment. Nobody models this because the lead time lives in a
  procurement system, the generation profile in a performance model and the
  price in a market model — three different departments. This package has all
  three.

- :mod:`plant.risk.aggregate` — frequency and severity to a distribution of
  annual loss, with **tail value at risk** led with rather than average annual
  loss. On the reference plant 96% of simulated years have no loss at all, so
  the average annual loss of $102k describes almost no actual year, while the
  1-in-100 TVaR is $8.0M. Those are different questions with answers two
  orders of magnitude apart, and a lender is asking the second one.

**The through-line to the rest of the package.** The severity comes from
:mod:`plant.hazard.fragility`, which already prices one failure against a
simulated year rather than a capacity factor — so a transformer that fails in
December costs less than one that fails in June. The repair cost and the lead
time come from :mod:`plant.sku`, as bands. The revenue per hour comes from
:mod:`plant.econ`, at the captured price rather than the average. The risk
layer is where those stop being three facts and become one number.

**What belongs to ``rsk``.** The correlated aggregation. Failures are not
independent — many units failing in the same storm is structural, not
incidental — and :func:`~plant.risk.aggregate.correlated_tail_penalty` shows
the effect is real without being able to size it, because reclumping one
exposure is a poor stand-in for a hailstorm that takes modules, trackers and
enclosures at once. The hand-off is a data contract rather than an import, for
the same reason the ``hzrd`` bridge is: ``rsk``'s kernels reach a foundation
layer that imports ``pyspark``, and a loss aggregation should not install
Spark.
"""

from __future__ import annotations

from plant.risk.aggregate import (
    RETURN_PERIODS,
    Exposure,
    LossDistribution,
    aggregate,
    correlated_tail_penalty,
    exposures_from_rsk_records,
    to_rsk_portfolio,
)
from plant.risk.downtime import (
    FIELD_REPAIRABLE_FRACTION,
    INSTALLATION_WEEKS,
    MOBILE_SUBSTATION_WEEKS,
    OutageDuration,
    SpareValue,
    Strategy,
    outage_duration,
    spare_value,
)

__all__ = [
    "FIELD_REPAIRABLE_FRACTION",
    "INSTALLATION_WEEKS",
    "MOBILE_SUBSTATION_WEEKS",
    "RETURN_PERIODS",
    "Exposure",
    "LossDistribution",
    "OutageDuration",
    "SpareValue",
    "Strategy",
    "aggregate",
    "correlated_tail_penalty",
    "exposures_from_rsk_records",
    "outage_duration",
    "spare_value",
    "to_rsk_portfolio",
]

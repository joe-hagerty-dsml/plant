"""How long the plant is down, which is a procurement fact rather than a repair time.

**The finding this module exists for: a generator step-up transformer costs
about $1.9M and has a 78 to 162 week lead time.** A 100 MW plant that loses
one and has no spare is out for two to three years, and at a 22.6% capacity
factor and $38/MWh that is roughly $17M of lost revenue against $1.9M of
equipment — nine times the replacement cost.

Nobody models this, and the reason is structural rather than negligent: the
lead time lives in a procurement system, the generation profile lives in a
performance model, and the price lives in a market model. They are three
different departments. This package has all three, so it can say the thing
that follows from having them: **for high-voltage equipment, the outage
duration is set by the supply chain and not by the crew.**

The consequence for risk work is that business interruption dominates
physical damage for exactly the assets where a replacement-cost table looks
most adequate. A property schedule that lists a transformer at $1.9M is not
wrong about the transformer; it is wrong about the loss.

Repair, replace, or spare
-------------------------
Three strategies with very different durations, and the model keeps them
apart:

- **Repair in place.** Available for some failures and not others. A bushing
  or a tap changer is a field repair of weeks; core or winding damage is not
  repairable in place at any duration.
- **Replace from the market.** The lead time. This is the case the lead-time
  band describes.
- **Replace from a spare.** Installation only — typically two to six weeks for
  a transformer, because the civil work and the bus are already there.

A spare is capital that earns nothing and sits in a yard, which is why it is
usually refused. :func:`spare_value` prices it properly, and **the answer is
usually that it does not pay for itself** — which is worth stating because the
opposite was this module's first guess.

For the 100 MW reference plant the arithmetic runs: a GSU failure is an 88
week outage at the midpoint, which is 14,000 hours at $869/hour of lost
revenue, or **$12.3M against $1.9M of equipment — 6.5 times the replacement
cost**. That is the finding. But a GSU fails at perhaps 0.2 to 1% a year, so
the *expected* annual loss is $25k to $123k and the spare breaks even at a
1.21%/yr failure rate, above the plausible range.

So on expected value, no. **And utilities hold the spare anyway, for a reason
that is correct rather than irrational**: a $12.3M loss against $8.7M of
annual revenue is not a cost event, it is a financing event. It breaches debt
service coverage, triggers a default, and can cost the equity the project
regardless of the insurance recovery's eventual arrival. Expected value is the
wrong decision rule for a loss larger than a year's revenue, and
:mod:`plant.risk.aggregate` reports tail measures for exactly this reason:
``SpareValue`` answers the expected-value question and says in its own
docstring that the expected-value question is not the only one.

What this does not model
------------------------
Shared spares. A developer with eleven plants on the same GSU design needs
fewer than eleven spares, and how many fewer is a queueing problem with a
non-trivial answer. :func:`spare_value` prices one spare for one plant and
says so; the portfolio version belongs with ``rsk``, which already thinks in
portfolios.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from plant.hazard.exposure import AssetClass
from plant.sku.records import CostBand

__all__ = [
    "Strategy",
    "OutageDuration",
    "outage_duration",
    "FIELD_REPAIRABLE_FRACTION",
    "INSTALLATION_WEEKS",
    "SpareValue",
    "spare_value",
    "MOBILE_SUBSTATION_WEEKS",
]


class Strategy(StrEnum):
    """How the failed asset is put back."""

    FIELD_REPAIR = "field repair"
    REPLACE_FROM_MARKET = "replace from market"
    REPLACE_FROM_SPARE = "replace from spare"
    MOBILE_SUBSTITUTE = "mobile substitute"


#: Fraction of failures repairable in the field, by asset class. The rest
#: need a replacement unit.
#:
#: These are the least certain numbers in this module and they move the answer
#: a lot — a transformer that is 80% field-repairable has a fifth of the
#: business interruption exposure of one that is 20%. The values below are
#: the direction the industry reports rather than a fit to a failure database,
#: and the honest treatment is to sweep them, which
#: ``benchmarks/downtime.py`` does.
FIELD_REPAIRABLE_FRACTION: dict[AssetClass, float] = {
    AssetClass.MODULE: 1.0,
    AssetClass.TRACKER: 0.95,
    AssetClass.TRACKER_FOUNDATION: 0.90,
    AssetClass.DC_CONDUCTOR: 1.0,
    AssetClass.COLLECTION_CONDUCTOR: 0.85,
    AssetClass.INVERTER_ENCLOSURE: 0.60,
    AssetClass.TRANSFORMER: 0.30,
    AssetClass.SWITCHGEAR: 0.50,
    AssetClass.SUBSTATION_CIVIL: 0.95,
}

#: Weeks to install a replacement that is already on site, by asset class.
#: Short for everything, because the engineering and the civil work are done —
#: which is the entire argument for holding a spare.
INSTALLATION_WEEKS: dict[AssetClass, float] = {
    AssetClass.MODULE: 0.5,
    AssetClass.TRACKER: 1.0,
    AssetClass.TRACKER_FOUNDATION: 3.0,
    AssetClass.DC_CONDUCTOR: 0.5,
    AssetClass.COLLECTION_CONDUCTOR: 2.0,
    AssetClass.INVERTER_ENCLOSURE: 2.0,
    AssetClass.TRANSFORMER: 4.0,
    AssetClass.SWITCHGEAR: 3.0,
    AssetClass.SUBSTATION_CIVIL: 6.0,
}

#: Weeks to deploy a mobile substation, where one is available and the voltage
#: class permits. A real and frequently-overlooked mitigation at distribution
#: voltages — and essentially unavailable above about 138 kV, which is where
#: the lead times are worst. That inversion is the problem: the mitigation
#: exists exactly where the exposure does not.
MOBILE_SUBSTATION_WEEKS = 3.0


@dataclass(frozen=True)
class OutageDuration:
    """How long the plant is down, and which strategy decided it.

    Parameters
    ----------
    hours_low, hours_mid, hours_high:
        A band, because the lead time is a band. Carrying a point estimate
        here would discard the only honest thing known about a supply chain.
    driven_by:
        Which term dominates. ``"lead time"`` is the finding; ``"crew"`` means
        the asset is a normal maintenance item and a replacement-cost table
        would have been adequate.
    """

    asset: AssetClass
    strategy: Strategy
    hours_low: float
    hours_mid: float
    hours_high: float
    driven_by: str
    note: str = ""

    @property
    def weeks_mid(self) -> float:
        return self.hours_mid / 168.0

    @property
    def years_mid(self) -> float:
        return self.hours_mid / 8760.0

    def describe(self) -> str:
        return (
            f"{self.asset} by {self.strategy}: "
            f"{self.hours_low / 168:.0f}-{self.weeks_mid:.0f}-"
            f"{self.hours_high / 168:.0f} weeks "
            f"({self.years_mid:.2f} years at the midpoint), driven by "
            f"{self.driven_by}"
        )


def outage_duration(
    asset: AssetClass,
    *,
    lead_time: CostBand | None = None,
    strategy: Strategy | None = None,
    field_repair_weeks: float = 4.0,
    spare_on_site: bool = False,
    mobile_available: bool = False,
) -> OutageDuration:
    """How long a failure of this asset keeps the plant down.

    Parameters
    ----------
    lead_time:
        The part's :class:`~plant.sku.records.CostBand`, which carries the
        lead-time band. Required for :attr:`Strategy.REPLACE_FROM_MARKET`,
        because that strategy *is* the lead time and substituting a guess
        would discard the only data that distinguishes a transformer from a
        fuse.
    strategy:
        Forced, or inferred from ``spare_on_site`` and ``mobile_available``.
        Inference picks the fastest available, which is what an operator
        does.

    Notes
    -----
    The expected duration blends field repair and replacement by the
    field-repairable fraction — a transformer that is 30% field-repairable
    spends 30% of its failures in a four-week repair and 70% waiting for a new
    unit. That blend is what makes the expected duration much shorter than the
    lead time and still much longer than the repair time, and reporting
    either endpoint alone is the error.
    """
    repairable = FIELD_REPAIRABLE_FRACTION.get(asset, 0.5)
    install = INSTALLATION_WEEKS.get(asset, 4.0)

    if strategy is None:
        if spare_on_site:
            strategy = Strategy.REPLACE_FROM_SPARE
        elif mobile_available:
            strategy = Strategy.MOBILE_SUBSTITUTE
        else:
            strategy = Strategy.REPLACE_FROM_MARKET

    if strategy is Strategy.FIELD_REPAIR:
        weeks = (field_repair_weeks * 0.6, field_repair_weeks, field_repair_weeks * 2.0)
        return OutageDuration(
            asset=asset,
            strategy=strategy,
            hours_low=weeks[0] * 168.0,
            hours_mid=weeks[1] * 168.0,
            hours_high=weeks[2] * 168.0,
            driven_by="crew",
            note=(
                "Field repair only. Forcing this strategy asserts the failure "
                "is repairable in place, which for a transformer is true of "
                f"about {100 * repairable:.0f}% of failures and false of the "
                "rest - core and winding damage is not a field repair at any "
                "duration."
            ),
        )

    if strategy is Strategy.REPLACE_FROM_SPARE:
        blended = tuple(
            repairable * field_repair_weeks + (1.0 - repairable) * install * factor
            for factor in (0.7, 1.0, 1.8)
        )
        return OutageDuration(
            asset=asset,
            strategy=strategy,
            hours_low=blended[0] * 168.0,
            hours_mid=blended[1] * 168.0,
            hours_high=blended[2] * 168.0,
            driven_by="crew",
            note=(
                "A spare on site removes the lead time entirely. That is the "
                "whole value of holding one, and it is why the spare question "
                "is a lead-time question rather than a failure-rate question."
            ),
        )

    if strategy is Strategy.MOBILE_SUBSTITUTE:
        return OutageDuration(
            asset=asset,
            strategy=strategy,
            hours_low=MOBILE_SUBSTATION_WEEKS * 0.7 * 168.0,
            hours_mid=MOBILE_SUBSTATION_WEEKS * 168.0,
            hours_high=MOBILE_SUBSTATION_WEEKS * 2.0 * 168.0,
            driven_by="mobilization",
            note=(
                "Mobile substations are real and frequently overlooked at "
                "distribution voltages, and essentially unavailable above "
                "about 138 kV - which is where the lead times are worst. The "
                "mitigation exists exactly where the exposure does not."
            ),
        )

    # Replace from market: the lead time is the answer.
    if lead_time is None or lead_time.lead_time_weeks_low is None:
        raise ValueError(
            f"replacing a {asset} from the market needs a lead-time band. That "
            "strategy is the lead time, and substituting a guess would discard "
            "the one piece of data that distinguishes a transformer from a "
            "fuse. plant.sku parts carry it on their CostBand."
        )
    low_weeks = lead_time.lead_time_weeks_low + install
    high_weeks = lead_time.lead_time_weeks_high + install
    mid_weeks = 0.5 * (low_weeks + high_weeks)

    blended = tuple(
        repairable * field_repair_weeks + (1.0 - repairable) * weeks
        for weeks in (low_weeks, mid_weeks, high_weeks)
    )
    driver = "lead time" if (1.0 - repairable) * mid_weeks > field_repair_weeks else "crew"
    return OutageDuration(
        asset=asset,
        strategy=strategy,
        hours_low=blended[0] * 168.0,
        hours_mid=blended[1] * 168.0,
        hours_high=blended[2] * 168.0,
        driven_by=driver,
        note=(
            f"{100 * repairable:.0f}% of failures are a {field_repair_weeks:.0f} "
            f"week field repair; the rest wait {low_weeks:.0f} to "
            f"{high_weeks:.0f} weeks for a unit plus installation. Reporting "
            "either endpoint alone is the error - the repair time understates "
            "it and the lead time overstates it."
        ),
    )


@dataclass(frozen=True)
class SpareValue:
    """Whether holding a spare is worth its capital.

    The comparison is the spare's capital against the **expected** business
    interruption it avoids. Both are present values; the spare is paid once
    and the avoided loss accrues over the plant's life.

    **Expected value is not the only decision rule here, and for this asset it
    is probably the wrong one.** A single GSU loss on the reference plant is
    $12.3M against $8.7M of annual revenue — larger than a year's revenue,
    which makes it a financing event rather than a cost event: it breaches
    debt service coverage and can cost the equity the project whatever the
    insurance recovery eventually does. A decision rule that averages a
    project-ending loss against twenty-five years of not having it is
    answering a different question from the one the lender is asking. See
    :mod:`plant.risk.aggregate` for the tail measures, and read
    :attr:`breakeven_failure_rate` as the thing to argue about rather than
    :attr:`worth_it` as a verdict.
    """

    asset: AssetClass
    spare_capital_usd: float
    annual_failure_rate: float
    avoided_hours_per_failure: float
    revenue_per_hour_usd: float
    years: int
    discount_rate: float

    @property
    def annual_avoided_usd(self) -> float:
        return (
            self.annual_failure_rate
            * self.avoided_hours_per_failure
            * self.revenue_per_hour_usd
        )

    @property
    def avoided_pv_usd(self) -> float:
        from plant.econ.finance import present_value  # noqa: PLC0415

        return present_value(
            np.full(self.years, self.annual_avoided_usd), self.discount_rate
        )

    @property
    def net_pv_usd(self) -> float:
        return self.avoided_pv_usd - self.spare_capital_usd

    @property
    def worth_it(self) -> bool:
        return self.net_pv_usd > 0.0

    @property
    def breakeven_failure_rate(self) -> float:
        """The annual failure rate at which the spare pays for itself.

        Reported because it is the number to argue about. A spare justified
        at a 0.4%/yr failure rate is justified; one that needs 8%/yr is a
        statement that the asset fails every twelve years, which it does not.
        """
        if self.annual_avoided_usd <= 0:
            return float("inf")
        return (
            self.annual_failure_rate
            * self.spare_capital_usd
            / self.avoided_pv_usd
            if self.avoided_pv_usd > 0
            else float("inf")
        )

    def describe(self) -> str:
        verdict = "worth it" if self.worth_it else "not worth it"
        return (
            f"{self.asset} spare: ${self.spare_capital_usd:,.0f} capital against "
            f"${self.avoided_pv_usd:,.0f} of avoided interruption over "
            f"{self.years} years - {verdict} by "
            f"${abs(self.net_pv_usd):,.0f}. Breaks even at a "
            f"{100 * self.breakeven_failure_rate:.2f}%/yr failure rate "
            f"(assumed {100 * self.annual_failure_rate:.2f}%)."
        )


def spare_value(
    asset: AssetClass,
    *,
    spare_capital_usd: float,
    annual_failure_rate: float,
    market_duration: OutageDuration,
    spare_duration: OutageDuration,
    revenue_per_hour_usd: float,
    years: int = 25,
    discount_rate: float = 0.06,
) -> SpareValue:
    """Price one spare for one plant.

    Not a portfolio. A developer with eleven plants on the same design needs
    fewer than eleven spares and how many fewer is a queueing problem — that
    belongs with ``rsk``, which already thinks in portfolios. This function
    answers the single-plant question and does not pretend to the other one.

    The avoided hours are the **difference between the two strategies'
    midpoints**, not the market duration itself: holding a spare does not
    eliminate the outage, it shortens it to an installation.
    """
    if annual_failure_rate < 0.0:
        raise ValueError("a failure rate cannot be negative")
    avoided = market_duration.hours_mid - spare_duration.hours_mid
    if avoided < 0:
        raise ValueError(
            "the spare strategy is slower than the market one, which means "
            "the two durations have been passed the wrong way round"
        )
    return SpareValue(
        asset=asset,
        spare_capital_usd=spare_capital_usd,
        annual_failure_rate=annual_failure_rate,
        avoided_hours_per_failure=avoided,
        revenue_per_hour_usd=revenue_per_hour_usd,
        years=years,
        discount_rate=discount_rate,
    )

"""From per-asset frequency and severity to a loss distribution.

Phase 7. :mod:`plant.hazard.fragility` produces one record per (asset, peril)
with an annual frequency and a severity; this turns a pile of those into the
distribution of annual loss, and reports the measures a lender and an insurer
actually ask for.

**Why a distribution rather than an expected value.** The reference plant's
single largest loss — a generator step-up transformer with no spare — is
$12.3M against $8.7M of annual revenue and a 0.5%/yr frequency. Its expected
annual loss is $62k, which rounds to nothing in a pro forma and tells a lender
nothing it needs to know. The question a lender asks is not "what is the
average" but "what happens in the bad year", and those have different answers
by two orders of magnitude.

The three measures, and what each is for
----------------------------------------
**Average annual loss** is the premium-equivalent: what the risk costs per
year if you could average over many identical plants and many years. It is
the right number for a reserve and the wrong one for a covenant.

**Value at risk** at a return period is the loss exceeded with that
probability. The 1-in-100 loss is the conventional reporting point. It is
widely used and it has a known defect: it says nothing about what lies beyond
it, and two portfolios with identical 100-year losses can have entirely
different 250-year losses.

**Tail value at risk** is the average loss *given* that the threshold is
exceeded. It is the measure that fixes the defect, it is coherent in the
technical sense (sub-additive, so diversification cannot make it worse), and
it is what a well-run risk function reports. This module reports all three and
leads with TVaR.

What is modelled here and what belongs to ``rsk``
-------------------------------------------------
This module does the **independent** compound-Poisson aggregation: draw a
Poisson count per exposure, draw severities, sum. That is correct when
failures are independent given the weather.

They are not. The dependence that matters is many units failing in the *same
storm*, and it is structural rather than incidental — a hailstorm that takes
one tracker row takes the field. Independent aggregation understates the tail
of a correlated portfolio substantially, and this module **says so in its
output** rather than leaving it to be discovered: every
:class:`LossDistribution` carries a note, and :func:`correlated_tail_penalty`
quantifies roughly how much is being left out.

Putting the dependence back is ``rsk``'s episode resample, which draws whole
weather episodes and lets every exposed asset respond to the same one. The
division of labour is deliberate and the hand-off is a data contract rather
than an import, for the same reason the ``hzrd`` bridge is: ``rsk``'s kernels
reach a foundation layer that imports ``pyspark``, and a loss aggregation
should not install Spark.

References
----------
Artzner, P., Delbaen, F., Eber, J.-M., Heath, D. (1999). "Coherent measures of
risk." *Mathematical Finance* 9(3), 203-228 — why TVaR and not VaR.

Klugman, S., Panjer, H., Willmot, G. (2012). *Loss Models: From Data to
Decisions*, 4th ed. — the compound-Poisson treatment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Exposure",
    "LossDistribution",
    "aggregate",
    "exposures_from_rsk_records",
    "correlated_tail_penalty",
    "RETURN_PERIODS",
    "to_rsk_portfolio",
]

#: Return periods reported by default. 1-in-100 is the conventional point;
#: 1-in-250 is included because the gap between them is where VaR's defect
#: shows, and 1-in-10 because a plant operator cares about the bad year far
#: more often than the catastrophic one.
RETURN_PERIODS = (10.0, 25.0, 100.0, 250.0)


@dataclass(frozen=True)
class Exposure:
    """One (asset, peril) exposure: how often, and how much.

    Parameters
    ----------
    annual_frequency:
        Expected failures per year across the whole fleet of this class. The
        Poisson parameter.
    severity_usd:
        Cost of one failure. A point estimate here is a simplification and a
        deliberate one — the severity *distribution* matters less than the
        frequency for a plant portfolio, because the big severities are
        structural (a GSU outage is a GSU outage) rather than random.
    severity_cv:
        Coefficient of variation on the severity, if a distribution is
        wanted. Zero gives a fixed severity. A lognormal is used when
        positive, because loss severities are positive and right-skewed and
        nothing else as simple is both.
    """

    asset: str
    peril: str
    annual_frequency: float
    severity_usd: float
    severity_cv: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        if self.annual_frequency < 0.0:
            raise ValueError(f"{self.asset}/{self.peril}: negative frequency")
        if self.severity_usd < 0.0:
            raise ValueError(f"{self.asset}/{self.peril}: negative severity")
        if self.severity_cv < 0.0:
            raise ValueError(f"{self.asset}/{self.peril}: negative severity CV")

    @property
    def expected_annual_usd(self) -> float:
        return self.annual_frequency * self.severity_usd

    @property
    def return_period_years(self) -> float:
        """One over the frequency: how often this exposure bites.

        Reported because it is the sanity check a reader can apply without
        the model. An exposure with a 3-year return period on a GSU is a
        modelling error, not a finding.
        """
        return 1.0 / self.annual_frequency if self.annual_frequency > 0 else float("inf")


@dataclass(frozen=True)
class LossDistribution:
    """Simulated annual losses, and the measures taken off them.

    Parameters
    ----------
    annual_losses_usd:
        One entry per simulated year. Kept rather than summarized, because
        every measure below is a different reduction of it and a reader who
        wants a fifth one should not need to re-run.
    """

    annual_losses_usd: np.ndarray
    exposures: tuple[Exposure, ...]
    years_simulated: int
    notes: tuple[str, ...] = ()
    contributions: dict[str, float] = field(default_factory=dict)

    @property
    def average_annual_usd(self) -> float:
        """The premium-equivalent. Right for a reserve, wrong for a covenant."""
        return float(np.mean(self.annual_losses_usd))

    @property
    def analytic_average_annual_usd(self) -> float:
        """The same thing computed in closed form, as a convergence check.

        A Monte Carlo average that disagrees with the analytic one by more
        than sampling error means the simulation is wrong, and this is the
        cheapest possible way to find out.
        """
        return sum(e.expected_annual_usd for e in self.exposures)

    @property
    def loss_free_fraction(self) -> float:
        """Fraction of years with no loss at all.

        For a plant portfolio this is usually most of them, and it is the
        reason an average annual loss describes almost no actual year.
        """
        return float(np.mean(self.annual_losses_usd <= 0.0))

    def value_at_risk(self, return_period: float) -> float:
        """Loss exceeded once every ``return_period`` years."""
        if return_period <= 1.0:
            raise ValueError("return period must exceed one year")
        return float(
            np.quantile(self.annual_losses_usd, 1.0 - 1.0 / return_period)
        )

    def tail_value_at_risk(self, return_period: float) -> float:
        """Average of the worst ``1/return_period`` fraction of years.

        The coherent measure, and the one to lead with. Two portfolios with
        identical 100-year losses can have entirely different 250-year
        losses; this is the measure that notices.

        Defined by **rank** rather than by threshold, and that is not a
        stylistic choice. The threshold form — average of the losses at or
        above the value at risk — degenerates whenever the quantile lands in
        a point mass, and for a plant portfolio it always lands in one:
        95 to 99% of simulated years have no loss at all, so a value at risk
        of zero selects *every* year and the tail measure collapses to the
        average annual loss. The first version of this method did exactly
        that, and it was caught by a clustering sweep where the 1-in-100
        TVaR came back at 2% of its independent value instead of above it.
        """
        if return_period <= 1.0:
            raise ValueError("return period must exceed one year")
        count = max(1, int(np.ceil(len(self.annual_losses_usd) / return_period)))
        worst = np.sort(self.annual_losses_usd)[-count:]
        return float(np.mean(worst))

    def exceedance_curve(
        self, periods: tuple[float, ...] = RETURN_PERIODS
    ) -> dict[float, dict[str, float]]:
        return {
            period: {
                "var_usd": self.value_at_risk(period),
                "tvar_usd": self.tail_value_at_risk(period),
            }
            for period in periods
        }

    def report(self, *, annual_revenue_usd: float | None = None) -> str:
        lines = ["Annual loss distribution", "=" * 24, ""]
        lines.append(
            f"  {self.years_simulated:,} simulated years, "
            f"{len(self.exposures)} exposures"
        )
        lines.append(
            f"  average annual loss  ${self.average_annual_usd:>14,.0f}"
        )
        lines.append(
            f"  analytic check       ${self.analytic_average_annual_usd:>14,.0f}"
        )
        lines.append(
            f"  loss-free years      {100 * self.loss_free_fraction:>14.1f}%"
        )
        lines.append("")
        lines.append(f"  {'return period':>14}  {'VaR':>14}  {'TVaR':>14}")
        lines.append("  " + "-" * 46)
        for period, values in self.exceedance_curve().items():
            lines.append(
                f"  {period:>12,.0f} yr  ${values['var_usd']:>13,.0f}  "
                f"${values['tvar_usd']:>13,.0f}"
            )
        if annual_revenue_usd:
            worst = self.tail_value_at_risk(100.0)
            lines.append("")
            lines.append(
                f"  The 1-in-100 TVaR is {worst / annual_revenue_usd:.2f}x annual "
                f"revenue of ${annual_revenue_usd:,.0f}."
            )
            if worst > annual_revenue_usd:
                lines.append(
                    "  A loss larger than a year's revenue is a financing event "
                    "rather than"
                )
                lines.append(
                    "  a cost event: it breaches debt service coverage. Expected "
                    "value is"
                )
                lines.append("  the wrong decision rule for it.")
        if self.contributions:
            lines.append("")
            lines.append("  Contribution to the 1-in-100 tail:")
            ordered = sorted(
                self.contributions.items(), key=lambda kv: -kv[1]
            )
            for name, share in ordered:
                lines.append(f"    {name:<44} {100 * share:5.1f}%")
        for note in self.notes:
            lines.append("")
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def aggregate(
    exposures: list[Exposure] | tuple[Exposure, ...],
    *,
    years: int = 100_000,
    seed: int = 0,
) -> LossDistribution:
    """Independent compound-Poisson aggregation.

    Draws a Poisson count per exposure per year, draws that many severities,
    and sums. Vectorized over years, so 100,000 years of a dozen exposures
    runs in well under a second.

    Parameters
    ----------
    years:
        Simulated years. The default of 100,000 gives a 1-in-250 loss
        estimated from 400 samples, which is enough for two significant
        figures and not more. A tail measure quoted to the dollar off a
        10,000-year run is quoting sampling noise.

    Notes
    -----
    **Independence is assumed and is wrong.** Many units failing in the same
    storm is the dependence that matters, it is structural rather than
    incidental, and independent aggregation understates a correlated tail
    substantially. Every result carries a note saying so, and
    :func:`correlated_tail_penalty` estimates the magnitude.
    """
    if not exposures:
        raise ValueError("no exposures to aggregate")
    if years < 1000:
        raise ValueError(
            f"{years} simulated years cannot estimate a 1-in-100 loss - that "
            "would be 10 samples in the tail. Use at least 1,000, and 100,000 "
            "for a 1-in-250."
        )

    rng = np.random.default_rng(seed)
    total = np.zeros(years, dtype=float)
    per_exposure = np.zeros((len(exposures), years), dtype=float)

    for index, exposure in enumerate(exposures):
        counts = rng.poisson(exposure.annual_frequency, years)
        if exposure.severity_cv <= 0.0:
            losses = counts * exposure.severity_usd
        else:
            # Lognormal severity with the stated mean and CV. Severities are
            # positive and right-skewed; nothing else as simple is both.
            sigma = np.sqrt(np.log(1.0 + exposure.severity_cv**2))
            mu = np.log(exposure.severity_usd) - 0.5 * sigma**2
            losses = np.zeros(years)
            drawn = int(counts.sum())
            if drawn:
                samples = rng.lognormal(mu, sigma, drawn)
                # Scatter the samples back into the years that drew them.
                # bincount over repeated year indices rather than reduceat
                # over cumulative edges: reduceat indexes past the end of the
                # sample array whenever the last years draw zero events, which
                # for a 0.4%/yr exposure is almost always.
                #
                # The counts are cast to ``intp`` because ``Generator.poisson``
                # returns int64 on every platform while ``arange`` returns the
                # platform word, and ``repeat`` refuses the narrowing cast. On
                # a 64-bit host the two coincide and this is a no-op; on
                # wasm32 - which is where the package runs in a browser -
                # arange is int32 and the uncast version raises.
                losses = np.bincount(
                    np.repeat(np.arange(years), counts.astype(np.intp)),
                    weights=samples,
                    minlength=years,
                )
        per_exposure[index] = losses
        total += losses

    # Who drives the tail. Euler-style: each exposure's average loss in the
    # years where the total exceeds its 1-in-100, as a share of the tail.
    threshold = np.quantile(total, 0.99)
    tail_years = total >= threshold
    contributions: dict[str, float] = {}
    if tail_years.any():
        tail_total = float(np.mean(total[tail_years]))
        if tail_total > 0:
            for index, exposure in enumerate(exposures):
                share = float(np.mean(per_exposure[index][tail_years])) / tail_total
                contributions[f"{exposure.asset} / {exposure.peril}"] = share

    notes = [
        "Failures are aggregated as independent, which they are not. Many "
        "units failing in the same storm is the dependence that matters and "
        "it is structural: a hailstorm that takes one tracker row takes the "
        "field. This understates the tail. Putting it back is rsk's episode "
        "resample - see to_rsk_portfolio.",
        f"A 1-in-250 loss off {years:,} years is estimated from about "
        f"{years // 250} tail samples. Quoting it to the dollar would be "
        "quoting sampling noise.",
    ]

    return LossDistribution(
        annual_losses_usd=total,
        exposures=tuple(exposures),
        years_simulated=years,
        notes=tuple(notes),
        contributions=contributions,
    )


def exposures_from_rsk_records(records: list[dict]) -> list[Exposure]:
    """Adapt :func:`plant.hazard.fragility.to_rsk_records` output.

    The hazard layer already resolves what a hazard index means and what an
    outage costs; this just reshapes its records so they can be aggregated
    locally as well as handed to ``rsk``. Both paths from the same records is
    the point — a local aggregation that disagreed with ``rsk`` on the
    independent case would mean one of them was wrong.
    """
    return [
        Exposure(
            asset=record["asset_class"],
            peril=record["peril"],
            annual_frequency=record["annual_frequency"],
            severity_usd=record["severity_usd"],
            note=(
                f"{100 * record.get('energy_share', 0.0):.0f}% of severity is "
                "lost generation"
            ),
        )
        for record in records
    ]


def correlated_tail_penalty(
    distribution: LossDistribution,
    *,
    clustering: float = 2.0,
    return_period: float = 100.0,
) -> dict[str, float]:
    """Roughly how much the independence assumption understates the tail.

    Re-aggregates with the frequency divided by ``clustering`` and the
    severity multiplied by it — same expected annual loss, events arriving in
    clumps. That is a crude stand-in for correlation and it is deliberately
    crude: a real treatment draws weather episodes, which is what ``rsk``
    does and what this function exists to argue for rather than replace.

    Returns the independent and clustered tail measures and the ratio. For a
    plant portfolio the ratio is typically 1.5 to 3 at the 1-in-100 point,
    which is the size of the thing being left out.
    """
    if clustering < 1.0:
        raise ValueError("clustering must be at least 1 (1 is independence)")
    clustered = [
        Exposure(
            asset=e.asset,
            peril=e.peril,
            annual_frequency=e.annual_frequency / clustering,
            severity_usd=e.severity_usd * clustering,
            severity_cv=e.severity_cv,
        )
        for e in distribution.exposures
    ]
    other = aggregate(clustered, years=distribution.years_simulated, seed=1)
    independent_tvar = distribution.tail_value_at_risk(return_period)
    clustered_tvar = other.tail_value_at_risk(return_period)
    return {
        "independent_tvar_usd": independent_tvar,
        "clustered_tvar_usd": clustered_tvar,
        "ratio": clustered_tvar / independent_tvar
        if independent_tvar > 0
        else float("inf"),
        "clustering": clustering,
        "average_annual_unchanged": other.average_annual_usd,
    }


def to_rsk_portfolio(
    exposures: list[Exposure] | tuple[Exposure, ...],
    *,
    plant_id: str,
    annual_revenue_usd: float,
    years: int = 200_000,
) -> dict:
    """The hand-off contract to ``rsk``, as data rather than an import.

    ``rsk``'s kernels reach a foundation layer that imports ``pyspark``, so a
    loss aggregation that imported ``rsk`` would install Spark — the same
    reason :mod:`plant.hazard.perils` crosses to ``hzrd`` by contract. What
    goes across is a portfolio of exposures; what comes back is a correlated
    aggregation this module cannot do.

    The ``independent_tvar_100`` field is included deliberately: it is this
    module's answer to the same question, and a correlated result that came
    back *below* it would mean something had gone wrong on one side.

    It is simulated at 200,000 years rather than the 20,000 the first version
    used, because a cross-check is only as good as its own precision: at
    20,000 years the 1-in-100 TVaR is estimated from 200 samples and came out
    9% above the 200,000-year value, which is more than the difference the
    check is meant to detect. The contract reports
    ``independent_tvar_100_samples`` so the other side can see how tight the
    comparison is rather than having to assume.
    """
    local = aggregate(exposures, years=years, seed=0)
    return {
        "schema": "plant.risk.portfolio/1",
        "plant_id": plant_id,
        "annual_revenue_usd": annual_revenue_usd,
        "exposures": [
            {
                "asset_class": e.asset,
                "peril": e.peril,
                "annual_frequency": e.annual_frequency,
                "severity_usd": e.severity_usd,
                "severity_cv": e.severity_cv,
            }
            for e in exposures
        ],
        "independent_average_annual_usd": local.analytic_average_annual_usd,
        "independent_tvar_100_usd": local.tail_value_at_risk(100.0),
        "independent_tvar_100_samples": max(1, years // 100),
        "simulated_years": years,
        "contract_note": (
            "Frequencies are independent given the weather. The correlated "
            "aggregation is rsk's episode resample. A correlated TVaR below "
            "independent_tvar_100_usd indicates an error on one side."
        ),
    }

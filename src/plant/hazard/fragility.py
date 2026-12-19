"""Hazard to failure to consequence: what ``plant`` hands to ``rsk``.

The division of labour the plan sets out: ``plant`` supplies the fragility
curves per equipment class and the consequence model — MWh not generated,
priced — and ``rsk`` does the rest of the chain: Poisson frequency,
compound-Poisson severity, TVaR, Euler allocation. This module is ``plant``'s
half.

**It is written around a mistake that was expensive to make once already.**
The roadmap records it: a lognormal fragility with the library's default
median of 0.6 applied to a *normalized* hazard index produced \\$64 bn of
required capital with no spread in it. Two things went wrong and both are
structural rather than arithmetic:

1. **A normalized index is not an intensity measure.** An index scaled to
   roughly [0, 1] against a local climatology says how unusual today is for
   this place. A fragility curve needs a physical intensity — metres per
   second, millimetres of ice, a flood depth — because the equipment does not
   know what is usual here. Feeding one to the other gives a curve whose
   median is in units of nothing.
2. **An uncalibrated median is a guess with a decimal point.** A median of
   0.6 against an index that spends most of its time near 0.3 puts every site
   on the same part of the curve, which is why the capital came out with no
   spread: the model had no information in it.

So :class:`Fragility` **requires** a calibration step before it will produce
probabilities. :meth:`Fragility.calibrate` solves the median against an
observed annual failure rate for that equipment class, and
:meth:`Fragility.probability` raises if it was never called. That is a
deliberate obstacle. An uncalibrated curve is worse than no curve, because it
produces a number.

**The consequence is energy, not equipment.** A failed pad-mount costs its
replacement, and it costs every megawatt-hour the forty inverters behind it
would have produced during the outage. For a utility-scale plant the second
is usually the larger, and it is the one that needs the plant model: the
energy lost depends on what the weather was doing during the repair and on
what the node was paying for it. :func:`consequence` computes that from a
simulated year, and :func:`to_rsk_records` shapes it for the hand-off.

References
----------
FEMA (2020). *Hazus Earthquake Model Technical Manual*, chapter on fragility
curve construction — the lognormal form and the meaning of its two
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import lognorm, norm

from plant.hazard.exposure import AssetClass
from plant.hazard.perils import Peril

__all__ = [
    "Fragility",
    "FRAGILITY_PRIORS",
    "Consequence",
    "consequence",
    "to_rsk_records",
]


@dataclass(frozen=True)
class Fragility:
    """A lognormal fragility curve for one (asset class, peril) pair.

    Parameters
    ----------
    asset, peril:
        What fails, and what to.
    intensity:
        The name and units of the intensity measure, as a single string —
        ``"3-second gust, m/s"``. Carried as text because its job is to stop
        a normalized index being passed in, and a type cannot do that.
    median:
        The intensity at which half of this equipment class fails. ``None``
        until :meth:`calibrate` has set it, and :meth:`probability` refuses
        to run while it is ``None``.
    beta:
        Lognormal dispersion. 0.3-0.6 covers most structural equipment;
        a tighter curve than 0.25 claims more knowledge of the failure mode
        than a fleet of forty transformers can support.
    calibrated_to:
        The observed annual failure rate the median was solved against, and
        the source of it. Empty until calibrated.
    """

    asset: AssetClass
    peril: Peril
    intensity: str
    beta: float = 0.45
    median: float | None = None
    calibrated_to: str = ""

    def __post_init__(self) -> None:
        if self.beta <= 0.0:
            raise ValueError("beta must be positive")
        if self.beta < 0.2:
            raise ValueError(
                f"beta of {self.beta} claims the failure intensity of this "
                "equipment class is known to within a few per cent. For a "
                "fleet of a few dozen units it is not."
            )
        if self.median is not None and self.median <= 0.0:
            raise ValueError("median intensity must be positive")

    def calibrate(
        self,
        intensities: np.ndarray,
        observed_annual_rate: float,
        *,
        years: float,
        source: str,
    ) -> Fragility:
        """Solve the median so the curve reproduces an observed failure rate.

        Parameters
        ----------
        intensities:
            The intensity series the fleet actually saw — one value per
            interval, in the units named by :attr:`intensity`.
        observed_annual_rate:
            Failures per unit per year, from maintenance records, an
            industry database, or a manufacturer's fleet statistics.
        years:
            How long ``intensities`` covers, so the modelled count can be
            put on the same footing.
        source:
            Where the rate came from. Required, and recorded on the result,
            because a calibrated curve whose calibration nobody can trace is
            an uncalibrated curve with better manners.

        Notes
        -----
        Solved by bisection on the median, which is monotone: a higher
        median gives a lower expected count. Bisection rather than a root
        finder because the bracket is known — the intensity series bounds it
        — and because a failure to bracket is itself the answer, meaning no
        median reproduces the observed rate and the dispersion or the
        intensity measure is wrong.
        """
        if not source:
            raise ValueError(
                "calibrate() needs a source for the observed rate. An "
                "untraceable calibration is the failure mode this whole "
                "module is shaped around."
            )
        if observed_annual_rate <= 0.0:
            raise ValueError("observed_annual_rate must be positive")
        if years <= 0.0:
            raise ValueError("years must be positive")

        x = np.asarray(intensities, dtype=float)
        x = x[np.isfinite(x) & (x > 0.0)]
        if x.size == 0:
            raise ValueError("no positive finite intensities to calibrate against")

        target = observed_annual_rate * years

        def expected(median: float) -> float:
            return float(np.sum(lognorm.cdf(x, self.beta, scale=median)))

        lo, hi = float(np.min(x)) * 1e-3, float(np.max(x)) * 1e3
        if expected(hi) > target:
            raise ValueError(
                f"even a median of {hi:.4g} {self.intensity} gives "
                f"{expected(hi):.3g} failures against an observed {target:.3g}. "
                "No median reproduces the rate: the intensity measure or beta "
                "is wrong, which is the finding rather than an error."
            )
        if expected(lo) < target:
            raise ValueError(
                f"even a median of {lo:.4g} {self.intensity} gives only "
                f"{expected(lo):.3g} failures against an observed "
                f"{target:.3g}. The fleet is failing more often than this "
                "peril can explain, so something else is breaking it."
            )

        for _ in range(200):
            middle = 0.5 * (lo + hi)
            if expected(middle) > target:
                lo = middle
            else:
                hi = middle
        median = 0.5 * (lo + hi)

        return replace(
            self,
            median=median,
            calibrated_to=f"{observed_annual_rate:.4g}/unit/yr from {source}",
        )

    def probability(self, intensities: np.ndarray) -> np.ndarray:
        """Probability of failure per interval, at the given intensities."""
        if self.median is None:
            raise ValueError(
                f"the {self.asset}/{self.peril} curve has no median. Call "
                "calibrate() against an observed failure rate first: an "
                "uncalibrated fragility produces a number, which is worse "
                "than producing nothing."
            )
        x = np.asarray(intensities, dtype=float)
        out = np.zeros(x.shape, dtype=float)
        valid = np.isfinite(x) & (x > 0.0)
        out[valid] = lognorm.cdf(x[valid], self.beta, scale=self.median)
        return out

    def intensity_at(self, probability: float) -> float:
        """The intensity at which failure probability reaches a level.

        The inverse of the curve, for stating a design condition: "this
        class has a 10% failure probability at 54 m/s" is a sentence an
        engineer can check against a wind map.
        """
        if self.median is None:
            raise ValueError("uncalibrated curve has no intensity scale")
        return float(self.median * np.exp(self.beta * norm.ppf(probability)))

    def describe(self) -> str:
        if self.median is None:
            return (
                f"{self.asset}/{self.peril}: UNCALIBRATED, beta {self.beta:.2f}, "
                f"intensity in {self.intensity}"
            )
        return (
            f"{self.asset}/{self.peril}: median {self.median:.4g} "
            f"{self.intensity}, beta {self.beta:.2f}, "
            f"10% at {self.intensity_at(0.1):.4g}, "
            f"calibrated to {self.calibrated_to}"
        )


#: Dispersion priors and intensity measures per pair. **Medians are absent on
#: purpose.** Every curve here must be calibrated against an observed rate
#: before it will produce a probability; shipping a median would be shipping
#: the mistake this module exists to prevent.
FRAGILITY_PRIORS: tuple[Fragility, ...] = (
    Fragility(
        AssetClass.MODULE, Peril.WIND, "3-second gust at module height, m/s", beta=0.40
    ),
    Fragility(
        AssetClass.TRACKER, Peril.WIND, "3-second gust at module height, m/s", beta=0.35
    ),
    Fragility(
        AssetClass.TRACKER_FOUNDATION,
        Peril.FROST_HEAVE,
        "frost penetration depth, m",
        beta=0.55,
    ),
    Fragility(
        AssetClass.COLLECTION_CONDUCTOR, Peril.ICE, "radial ice thickness, mm", beta=0.50
    ),
    Fragility(
        AssetClass.TRANSFORMER, Peril.FLOOD, "water depth above pad, m", beta=0.45
    ),
    Fragility(
        AssetClass.INVERTER_ENCLOSURE, Peril.FLOOD, "water depth above skid, m", beta=0.40
    ),
    Fragility(
        AssetClass.SWITCHGEAR, Peril.FLOOD, "water depth above pad, m", beta=0.40
    ),
    Fragility(
        AssetClass.SUBSTATION_CIVIL, Peril.FLOOD, "water depth above grade, m", beta=0.50
    ),
)


@dataclass(frozen=True)
class Consequence:
    """What one failure costs, split into the two parts that scale differently.

    Parameters
    ----------
    asset, peril:
        What failed.
    repair_cost_usd:
        The equipment and the labour. Roughly fixed per event.
    energy_lost_mwh:
        Generation the plant would have made during the outage, taken from a
        simulated year rather than from a capacity factor — so a transformer
        that fails in December costs less than one that fails in June, which
        a flat availability factor cannot say.
    revenue_lost_usd:
        That energy priced at the node. Zero when no price series was given,
        and reported separately so the energy number survives on its own.
    outage_hours:
        How long the plant or the affected fraction was down.
    affected_fraction:
        How much of the plant the failure takes with it. A pad-mount takes
        its own blocks; the substation takes everything. This is the term
        that makes a cheap asset expensive.
    """

    asset: AssetClass
    peril: Peril
    repair_cost_usd: float
    energy_lost_mwh: float
    revenue_lost_usd: float
    outage_hours: float
    affected_fraction: float

    @property
    def total_usd(self) -> float:
        return self.repair_cost_usd + self.revenue_lost_usd

    @property
    def energy_share_of_total(self) -> float:
        """How much of the cost is lost generation rather than equipment.

        The number that justifies coupling a hazard model to a plant model
        at all. If it is small, a replacement-cost table would have done.
        """
        total = self.total_usd
        return self.revenue_lost_usd / total if total else float("nan")


def consequence(
    asset: AssetClass,
    peril: Peril,
    net_poi_w: np.ndarray,
    *,
    outage_hours: float,
    affected_fraction: float,
    repair_cost_usd: float,
    interval_hours: float = 1.0,
    start_interval: int = 0,
    price_usd_per_mwh: np.ndarray | float = 0.0,
) -> Consequence:
    """Price one failure against a simulated year.

    Parameters
    ----------
    net_poi_w:
        The plant's net output per interval, from
        :attr:`plant.electrical.losses.LossWaterfall.net_poi_w`.
    outage_hours:
        Repair duration. The window starts at ``start_interval``, so the
        same failure can be priced in January and in July and the difference
        read off — which is the point of using a simulated year instead of a
        capacity factor.
    affected_fraction:
        The share of plant output the failure removes.
    price_usd_per_mwh:
        A scalar or a series as long as ``net_poi_w``. ``mkt`` supplies the
        series; a scalar is a flat PPA.

    Notes
    -----
    The energy lost is taken as the output the plant *would* have had, which
    treats the failure as independent of the weather that caused it. For a
    flood that is roughly true — the plant is generating when the water
    arrives. For a wind failure it is badly wrong in the conservative
    direction: the gust that destroys a tracker arrives with cloud, and the
    plant was not at full output. This function does not correct for that,
    and a correction needs the joint distribution rather than a factor.
    """
    if not 0.0 <= affected_fraction <= 1.0:
        raise ValueError("affected_fraction must be in [0, 1]")
    if outage_hours < 0.0:
        raise ValueError("outage_hours cannot be negative")

    output = np.asarray(net_poi_w, dtype=float)
    span = int(round(outage_hours / interval_hours))
    stop = min(start_interval + span, output.size)
    window = slice(start_interval, stop)

    lost_w = np.maximum(output[window], 0.0) * affected_fraction
    energy_mwh = float(np.sum(lost_w)) * interval_hours / 1e6

    price = np.asarray(price_usd_per_mwh, dtype=float)
    if price.ndim == 0:
        revenue = energy_mwh * float(price)
    else:
        if price.size != output.size:
            raise ValueError(
                f"price series has {price.size} values for {output.size} intervals"
            )
        revenue = float(
            np.sum(lost_w * price[window]) * interval_hours / 1e6
        )

    return Consequence(
        asset=asset,
        peril=peril,
        repair_cost_usd=repair_cost_usd,
        energy_lost_mwh=energy_mwh,
        revenue_lost_usd=revenue,
        outage_hours=outage_hours,
        affected_fraction=affected_fraction,
    )


def to_rsk_records(
    curves: dict[tuple[AssetClass, Peril], Fragility],
    intensities: dict[Peril, np.ndarray],
    consequences: dict[tuple[AssetClass, Peril], Consequence],
    *,
    unit_counts: dict[AssetClass, int],
) -> list[dict]:
    """Shape the hand-off: one record per (asset, peril) for ``rsk``.

    ``rsk`` wants a frequency and a severity per exposure and does the rest —
    compound-Poisson aggregation, tail measures, and the Euler allocation
    back onto the assets. What it should not have to do is decide what a
    hazard index means or how much energy an outage costs, which is why those
    are resolved here.

    Each record carries ``annual_frequency`` — the expected number of
    failures across the whole fleet of that class in a year — and
    ``severity_usd``, the cost of one. It also carries ``energy_share``, so a
    reviewer can see at a glance which exposures are equipment problems and
    which are generation problems.

    Notes
    -----
    The frequency is the sum of per-interval probabilities times the unit
    count, which is the expected count under the assumption that failures
    within a year are rare and independent *given the weather*. The
    dependence that matters — many units failing in the same storm — is
    structural, not incidental, and is exactly what ``rsk``'s episode
    resample exists to put back. Collapsing it to a frequency here and
    letting ``rsk`` restore it is the division of labour; pretending the
    frequency already contains it is the error the roadmap's second lesson
    records.
    """
    records: list[dict] = []
    for key, curve in sorted(curves.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        asset, peril = key
        if peril not in intensities:
            raise KeyError(f"no intensity series for {peril}")
        probability = curve.probability(intensities[peril])
        units = unit_counts.get(asset, 0)
        if units <= 0:
            raise ValueError(f"no unit count for {asset}")
        cost = consequences.get(key)
        if cost is None:
            raise KeyError(f"no consequence model for {asset}/{peril}")

        records.append(
            {
                "asset_class": str(asset),
                "peril": str(peril),
                "units": units,
                "annual_frequency": float(np.sum(probability)) * units,
                "severity_usd": cost.total_usd,
                "repair_usd": cost.repair_cost_usd,
                "revenue_usd": cost.revenue_lost_usd,
                "energy_lost_mwh": cost.energy_lost_mwh,
                "energy_share": cost.energy_share_of_total,
                "intensity_measure": curve.intensity,
                "median": curve.median,
                "beta": curve.beta,
                "calibrated_to": curve.calibrated_to,
            }
        )
    return records

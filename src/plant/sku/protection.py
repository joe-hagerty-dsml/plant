"""Time-current curves, and whether two devices coordinate.

The SKU database's job is to make losses and costs come from parts. Protection
is where that becomes something stronger: a relay is not a number, it is a
*curve*, and whether a plant's protection coordinates is a property of the
curves of every device in series — which is a question no amount of
nameplate data answers.

This is the piece the interconnection work rests on. A distribution utility
reviewing an interconnection application asks whether the plant's protection
will clear a fault before the utility's recloser does, whether it will trip
for faults it should not see, and whether it can be coordinated at all given
what is already on the circuit. Those are curve questions.

**Three curve forms, because three standards are in use and they are not
interchangeable.** A relay set to "very inverse" under IEEE C37.112 and one
set to "very inverse" under IEC 60255 have *different curves* — the IEC form
has no constant term and a different exponent — and a coordination study that
mixes them without noticing will pass on paper. Both forms are implemented
with their published constants, and :class:`CurveStandard` is required rather
than defaulted.

**Fuses are not relays and are not modelled as one.** A fuse has two curves —
minimum melt and total clear — and the gap between them is the whole of fuse
coordination. Representing a fuse by a single curve is the error that puts a
fuse and a relay a nominal 0.3 s apart and blows the fuse anyway.

**Coordination is reported as a margin at every current, not as a verdict.**
Same convention as the SKU resolver and the string sizing: "coordinates with
0.04 s of margin at 2 kA" is a different circuit from "coordinates with
0.31 s", and only the first one stops coordinating when the utility changes a
setting. :func:`coordination` returns the worst margin, the current it occurs
at, and the whole curve, because a study that reports only the worst case
cannot show *where* the problem is.

References
----------
IEEE Std C37.112-2018, *IEEE Standard for Inverse-Time Characteristics
Equations for Overcurrent Relays*.

IEC 60255-151:2009, *Measuring relays and protection equipment - Part 151:
Functional requirements for over/under current protection*.

IEEE Std 242-2001 (the Buff Book), *Recommended Practice for Protection and
Coordination of Industrial and Commercial Power Systems*, for the
coordinating time interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

__all__ = [
    "CurveStandard",
    "CurveShape",
    "CURVE_CONSTANTS",
    "TimeCurrentCurve",
    "FuseCurve",
    "DefiniteTime",
    "CoordinationResult",
    "coordination",
    "CTI_RELAY_RELAY",
    "CTI_RELAY_FUSE",
]

#: Coordinating time interval between two relays, in seconds. Covers the
#: upstream breaker's interrupting time, the downstream relay's overtravel,
#: and a safety allowance. 0.3 s is the Buff Book figure for electromechanical
#: relays with modern breakers; 0.2 s is defensible for numerical relays, and
#: using 0.2 where the utility expects 0.3 is how an application comes back.
CTI_RELAY_RELAY = 0.30

#: Relay against a downstream fuse: the relay must not operate before the
#: fuse has completely cleared, so the interval is measured against the
#: fuse's *total clear* curve and is shorter because a fuse has no
#: overtravel.
CTI_RELAY_FUSE = 0.20


class CurveStandard(StrEnum):
    """Which standard's equation a curve follows.

    Required on every curve, never defaulted. "Very inverse" names a
    different curve in each of these, and a study that mixes them without
    noticing coordinates on paper and not in the field.
    """

    IEEE = "IEEE C37.112"
    IEC = "IEC 60255-151"


class CurveShape(StrEnum):
    """The named characteristic. The constants differ by standard."""

    MODERATELY_INVERSE = "moderately_inverse"
    INVERSE = "inverse"
    VERY_INVERSE = "very_inverse"
    EXTREMELY_INVERSE = "extremely_inverse"
    LONG_TIME_INVERSE = "long_time_inverse"


@dataclass(frozen=True)
class CurveConstants:
    """``t = TD (A / ((I/Is)^p - 1) + B)`` for IEEE, ``B = 0`` for IEC.

    The two standards share a form and not the constants, and the IEC form
    has no ``B`` term at all. Writing them in one structure with ``B``
    allowed to be zero is what lets one evaluator serve both without a
    branch that could get the wrong one.
    """

    a: float
    b: float
    p: float


#: Published constants. The IEEE values are from C37.112 Table 1; the IEC
#: values from 60255-151 Table 1, where the time multiplier plays the role of
#: the time dial.
CURVE_CONSTANTS: dict[tuple[CurveStandard, CurveShape], CurveConstants] = {
    (CurveStandard.IEEE, CurveShape.MODERATELY_INVERSE): CurveConstants(
        a=0.0515, b=0.1140, p=0.02
    ),
    (CurveStandard.IEEE, CurveShape.VERY_INVERSE): CurveConstants(
        a=19.61, b=0.491, p=2.0
    ),
    (CurveStandard.IEEE, CurveShape.EXTREMELY_INVERSE): CurveConstants(
        a=28.2, b=0.1217, p=2.0
    ),
    (CurveStandard.IEC, CurveShape.INVERSE): CurveConstants(a=0.14, b=0.0, p=0.02),
    (CurveStandard.IEC, CurveShape.VERY_INVERSE): CurveConstants(
        a=13.5, b=0.0, p=1.0
    ),
    (CurveStandard.IEC, CurveShape.EXTREMELY_INVERSE): CurveConstants(
        a=80.0, b=0.0, p=2.0
    ),
    (CurveStandard.IEC, CurveShape.LONG_TIME_INVERSE): CurveConstants(
        a=120.0, b=0.0, p=1.0
    ),
}


@dataclass(frozen=True)
class TimeCurrentCurve:
    """An inverse-time overcurrent element: pickup, time dial, shape.

    Parameters
    ----------
    pickup_a:
        Current above which the element starts timing. Below it the element
        never operates, which the evaluator returns as ``inf`` rather than as
        a large number — a coordination study that treats "never" as "very
        slow" will find coordination where there is none.
    time_dial:
        The time dial setting (IEEE) or time multiplier (IEC). Scales the
        whole curve.
    instantaneous_a, instantaneous_delay_s:
        The 50-element: above this current the device operates in a fixed
        time regardless of the inverse curve. Optional, and when present it
        is usually what decides coordination at high fault current, because
        it cuts the curve off flat.
    minimum_time_s:
        Floor on operating time. Numerical relays have one; electromechanical
        ones effectively do too, through the disc's travel time.
    """

    standard: CurveStandard
    shape: CurveShape
    pickup_a: float
    time_dial: float = 1.0
    instantaneous_a: float | None = None
    instantaneous_delay_s: float = 0.016
    minimum_time_s: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if (self.standard, self.shape) not in CURVE_CONSTANTS:
            available = sorted(
                str(s) for (st, s) in CURVE_CONSTANTS if st is self.standard
            )
            raise KeyError(
                f"{self.standard} does not define a {self.shape} curve. It "
                f"defines: {available}. The two standards do not share their "
                "named characteristics, which is exactly the confusion this "
                "check exists to prevent."
            )
        if self.pickup_a <= 0 or self.time_dial <= 0:
            raise ValueError("pickup and time dial must be positive")

    @property
    def constants(self) -> CurveConstants:
        return CURVE_CONSTANTS[(self.standard, self.shape)]

    def operating_time_s(self, current_a: np.ndarray | float) -> np.ndarray:
        """Time to operate at a current. ``inf`` below pickup.

        Returning ``inf`` rather than a large finite number is deliberate:
        the element genuinely never operates below pickup, and a
        coordination margin computed against a finite stand-in would be a
        number about nothing.
        """
        current = np.asarray(current_a, dtype=float)
        constants = self.constants
        multiple = np.divide(
            current, self.pickup_a, out=np.zeros_like(current), where=current > 0
        )

        time = np.full(current.shape, np.inf)
        timing = multiple > 1.0
        if np.any(timing):
            denominator = multiple[timing] ** constants.p - 1.0
            time[timing] = self.time_dial * (
                constants.a / denominator + constants.b
            )
        time = np.maximum(time, self.minimum_time_s)

        if self.instantaneous_a is not None:
            tripped = current >= self.instantaneous_a
            time = np.where(tripped, self.instantaneous_delay_s, time)
        return time

    def describe(self) -> str:
        instantaneous = (
            f", 50 at {self.instantaneous_a:,.0f} A"
            if self.instantaneous_a is not None
            else ""
        )
        return (
            f"{self.label or 'relay'}: {self.standard} {self.shape}, "
            f"pickup {self.pickup_a:,.0f} A, TD {self.time_dial:g}{instantaneous}"
        )


@dataclass(frozen=True)
class FuseCurve:
    """A fuse, as the two curves it actually has.

    Parameters
    ----------
    min_melt_coefficient, min_melt_exponent:
        ``t = k I^-n`` fitted to the published minimum-melt curve, which is
        very nearly a straight line on log-log paper over the range that
        matters. The minimum-melt curve is what an *upstream* device must
        stay above.
    total_clear_coefficient, total_clear_exponent:
        The same for the total-clear curve, which is what a *downstream*
        device must stay below. The gap between the two is the whole of fuse
        coordination and is why a fuse cannot be represented by one curve.

    Notes
    -----
    Fuse coordination has a second criterion this does not check: the
    upstream fuse's minimum melt must stay above the downstream fuse's total
    clear *with no damage*, which conventionally means its minimum-melt curve
    derated to 75% to allow for pre-damage from prior through-faults. That
    derate is a judgement about operating history rather than a property of
    the part, so it belongs in the study rather than in the SKU.
    """

    rated_a: float
    min_melt_coefficient: float
    min_melt_exponent: float
    total_clear_coefficient: float
    total_clear_exponent: float
    speed_ratio: float = 7.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.min_melt_coefficient >= self.total_clear_coefficient:
            raise ValueError(
                f"{self.label or 'fuse'}: the minimum-melt curve is not below "
                "the total-clear curve. A fuse cannot finish clearing before "
                "it starts melting."
            )

    def min_melt_s(self, current_a: np.ndarray | float) -> np.ndarray:
        current = np.asarray(current_a, dtype=float)
        return np.where(
            current > 0,
            self.min_melt_coefficient
            * np.power(np.maximum(current, 1e-9), -self.min_melt_exponent),
            np.inf,
        )

    def total_clear_s(self, current_a: np.ndarray | float) -> np.ndarray:
        current = np.asarray(current_a, dtype=float)
        return np.where(
            current > 0,
            self.total_clear_coefficient
            * np.power(np.maximum(current, 1e-9), -self.total_clear_exponent),
            np.inf,
        )

    def operating_time_s(self, current_a: np.ndarray | float) -> np.ndarray:
        """Total clear, which is the time the circuit is actually faulted."""
        return self.total_clear_s(current_a)

    def describe(self) -> str:
        return (
            f"{self.label or 'fuse'}: {self.rated_a:,.0f} A, speed ratio "
            f"{self.speed_ratio:g}"
        )


@dataclass(frozen=True)
class DefiniteTime:
    """A fixed-time element, which is what most inverter-based plants use.

    IEEE 1547 trip settings are definite-time by construction — a voltage or
    frequency outside a band for a stated duration — and a plant whose only
    protection is its inverters' 1547 settings has no inverse-time curve to
    coordinate with at all. That is a real and common situation and it is why
    this exists alongside the curves: the coordination question for such a
    plant is whether the *utility's* device can be made selective against a
    flat 0.16 s trip, and the answer is often no.
    """

    pickup_a: float
    delay_s: float
    label: str = ""

    def operating_time_s(self, current_a: np.ndarray | float) -> np.ndarray:
        current = np.asarray(current_a, dtype=float)
        return np.where(current >= self.pickup_a, self.delay_s, np.inf)

    def describe(self) -> str:
        return (
            f"{self.label or 'definite time'}: {self.pickup_a:,.0f} A, "
            f"{self.delay_s:g} s"
        )


@dataclass(frozen=True)
class CoordinationResult:
    """Whether two devices coordinate, and by how much, at every current.

    Parameters
    ----------
    currents_a:
        The currents tested.
    margin_s:
        Upstream operating time minus downstream operating time minus the
        coordinating interval. Positive coordinates; negative does not.
    worst_margin_s, worst_current_a:
        The binding point. A study that reports only this cannot show where
        the problem is, which is why the whole curve comes back too.
    """

    currents_a: np.ndarray
    margin_s: np.ndarray
    upstream_s: np.ndarray
    downstream_s: np.ndarray
    interval_s: float
    upstream_label: str
    downstream_label: str

    @property
    def coordinates(self) -> bool:
        return bool(np.all(self.margin_s >= 0.0))

    @property
    def worst_index(self) -> int:
        finite = np.isfinite(self.margin_s)
        if not np.any(finite):
            return 0
        masked = np.where(finite, self.margin_s, np.inf)
        return int(np.argmin(masked))

    @property
    def worst_margin_s(self) -> float:
        return float(self.margin_s[self.worst_index])

    @property
    def worst_current_a(self) -> float:
        return float(self.currents_a[self.worst_index])

    def miscoordinated_range_a(self) -> tuple[float, float] | None:
        """The current band where coordination fails, if any.

        More useful than the worst point on its own: a band that sits above
        the maximum available fault current is a paper failure, and one that
        straddles the likely fault range is a real one. The study has the
        fault current; this has the band.
        """
        bad = self.margin_s < 0.0
        if not np.any(bad):
            return None
        return float(self.currents_a[bad].min()), float(self.currents_a[bad].max())

    def report(self) -> str:
        verdict = "coordinates" if self.coordinates else "DOES NOT COORDINATE"
        lines = [
            f"{self.upstream_label} over {self.downstream_label}: {verdict}",
            f"  coordinating interval {self.interval_s:g} s",
            f"  worst margin {self.worst_margin_s:+.3f} s at "
            f"{self.worst_current_a:,.0f} A",
        ]
        band = self.miscoordinated_range_a()
        if band is not None:
            lines.append(f"  fails between {band[0]:,.0f} A and {band[1]:,.0f} A")
        return "\n".join(lines)


def coordination(
    upstream,
    downstream,
    *,
    currents_a: np.ndarray | None = None,
    interval_s: float = CTI_RELAY_RELAY,
    max_current_a: float = 20_000.0,
) -> CoordinationResult:
    """Check that an upstream device stays clear of a downstream one.

    Parameters
    ----------
    upstream, downstream:
        Anything with ``operating_time_s``. A :class:`FuseCurve` as the
        *upstream* device is compared on its **minimum melt**, because the
        requirement is that it does not begin to melt before the downstream
        device has cleared; as the downstream device it is compared on its
        **total clear**. Getting that round the wrong way is the classic
        fuse-coordination error and is handled here rather than left to the
        caller.
    interval_s:
        The coordinating time interval. Use :data:`CTI_RELAY_FUSE` when the
        downstream device is a fuse.
    currents_a:
        Where to test. Defaults to a log-spaced sweep from just above the
        downstream pickup to ``max_current_a``, which is the range a
        coordination study actually plots.

    Notes
    -----
    Currents where *neither* device operates give an ``inf - inf`` margin,
    which is reported as ``inf`` — not as a failure. Two devices that both
    ignore a current are trivially selective at it.
    """
    if currents_a is None:
        floor = getattr(downstream, "pickup_a", None) or getattr(
            downstream, "rated_a", 10.0
        )
        currents_a = np.logspace(
            np.log10(max(floor * 1.05, 1.0)), np.log10(max_current_a), 200
        )
    currents = np.asarray(currents_a, dtype=float)

    up = (
        upstream.min_melt_s(currents)
        if isinstance(upstream, FuseCurve)
        else upstream.operating_time_s(currents)
    )
    down = (
        downstream.total_clear_s(currents)
        if isinstance(downstream, FuseCurve)
        else downstream.operating_time_s(currents)
    )

    with np.errstate(invalid="ignore"):
        margin = up - down - interval_s
    # Neither operates: trivially selective, not a failure.
    margin = np.where(np.isinf(up) & np.isinf(down), np.inf, margin)
    # Upstream never operates and downstream does: always selective.
    margin = np.where(np.isinf(up) & np.isfinite(down), np.inf, margin)
    # Downstream never operates and upstream does: the upstream device is
    # clearing a fault the downstream one cannot see, which is a selectivity
    # failure of a different kind and is reported as a negative margin.
    margin = np.where(np.isfinite(up) & np.isinf(down), -np.inf, margin)

    return CoordinationResult(
        currents_a=currents,
        margin_s=margin,
        upstream_s=up,
        downstream_s=down,
        interval_s=interval_s,
        upstream_label=getattr(upstream, "label", "") or "upstream",
        downstream_label=getattr(downstream, "label", "") or "downstream",
    )

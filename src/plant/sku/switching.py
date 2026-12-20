"""Breakers, reclosers, fuses, relays and instrument transformers.

The part of the database the interconnection work runs on. A utility
reviewing a generation interconnection asks four questions that are all
answered here and nowhere else in a plant model:

1. **Can the switchgear interrupt the fault the plant now contributes?** A
   synchronous machine raises available fault current by five to seven times
   its rating, and switchgear that was adequate the day before the
   application can need replacing. :class:`~plant.sku.records.BreakerSKU`
   carries the interrupting rating and the momentary withstand separately,
   because a breaker can be rated to carry a fault it cannot break.
2. **Does the protection coordinate?** A curve question, answered by
   :mod:`plant.sku.protection` using the curves these records build.
3. **Does the plant have the elements the utility is asking for?** A request
   for directional overcurrent cannot be satisfied by a relay with no 67
   element, however good its curves are, and
   :meth:`~plant.sku.records.RelaySKU.missing` is what says so.
4. **Is the metering to settlement standard?** A different accuracy question
   from protection, and the one that compounds over a decade of settlement.

**On the fuse curves.** Published K-link curves are per manufacturer and per
link, and are figures rather than equations. What is fitted here is the
*family*: a two-point power-law fit through the minimum-melt curve at twice
and ten times rated current, with the total-clear curve a fixed factor above
it. That reproduces the published shape to within a few per cent across the
range a coordination study plots, and it is marked representative for the
same reason the transformer table is. A real study substitutes the
manufacturer's own curve, and every coefficient is a constructor argument so
that it can.

**On the costs.** Every price carries its year, its scope and its source,
because equipment cost moved more between 2021 and 2024 than in the decade
before it and a figure without a year is a number with no meaning. Lead times
are carried alongside, because for high-voltage breakers and large
transformers the lead time, not the price, is what decides a project
schedule.

References
----------
IEEE Std C37.04-2018, *Standard for Ratings and Requirements for AC High
Voltage Circuit Breakers with Rated Maximum Voltage Above 1000 V*.

IEEE Std C37.42-2016, *Standard Specifications for High-Voltage Expulsion
Type Distribution Class Fuses*.

IEEE Std 1547-2018, clause 6, for the interconnection protection functions a
utility may require.
"""

from __future__ import annotations

from datetime import date

from plant.sku.records import (
    BreakerSKU,
    Confidence,
    CostBand,
    FuseSKU,
    InstrumentTransformerSKU,
    Provenance,
    RecloserSKU,
    RelaySKU,
    SKUClass,
)

__all__ = [
    "BREAKERS",
    "RECLOSERS",
    "FUSES",
    "RELAYS",
    "INSTRUMENT_TRANSFORMERS",
    "K_LINK_EXPONENT",
    "breaker_records",
    "recloser_records",
    "fuse_records",
    "relay_records",
    "instrument_transformer_records",
]

_ASSEMBLED = date(2026, 12, 19)

#: Slope of the K-link minimum-melt curve on log-log axes, from a two-point
#: fit at 2x and 10x rated current (10 s and 0.1 s). The K family is defined
#: by its speed ratio, so one exponent serves the whole family and the rating
#: enters only through the coefficient.
K_LINK_EXPONENT = 2.861

#: How far the total-clear curve sits above minimum melt. 1.6 is
#: representative across the K family; it narrows at high current, which this
#: single factor does not capture and which matters only above about 20x
#: rating.
_TOTAL_CLEAR_FACTOR = 1.6


def _provenance(source: str, version: str = "2026.1") -> Provenance:
    return Provenance(
        source=source,
        source_version=version,
        listed=_ASSEMBLED,
        date_basis="listed",
        retrieved=_ASSEMBLED,
        representative=True,
        redistributable=True,
    )


_SWITCHGEAR_PROV = _provenance("Representative switchgear (IEEE C37.04, C37.42)")
_RELAY_PROV = _provenance("Representative numerical relay (IEEE 1547 clause 6)")
_CT_PROV = _provenance("Representative instrument transformer (IEEE C57.13)")


def _cost(amount: float, basis: str, lead: float | None, source: str) -> CostBand:
    """A budgetary band around a midpoint.

    Budgetary rather than quoted, so the band comes out at the conventional
    +/-25%: these are order-of-magnitude figures for a class of part, not
    quotations for a serial number. The lead time gets the same treatment,
    because a 78-week breaker is 60 to 96 weeks depending on the quarter.
    """
    return CostBand.around(
        amount,
        basis=basis,
        year=2024,
        source=source,
        confidence=Confidence.BUDGETARY,
        lead_time_weeks=lead,
    )


_COST_SOURCE = (
    "order-of-magnitude budgetary pricing, 2024, representative rather than quoted"
)


# --------------------------------------------------------------------------
# Breakers
# --------------------------------------------------------------------------

def _breaker(
    key: str,
    *,
    kv: float,
    amps: float,
    interrupting_ka: float,
    cycles: float,
    bil_kv: float,
    medium: str,
    cost_usd: float,
    lead_weeks: float,
) -> BreakerSKU:
    return BreakerSKU(
        key=key,
        sku_class=SKUClass.BREAKER,
        provenance=_SWITCHGEAR_PROV,
        model=key,
        cost=_cost(cost_usd, "each", lead_weeks, _COST_SOURCE),
        voltage_class_kv=kv,
        continuous_a=amps,
        interrupting_ka=interrupting_ka,
        # Peak momentary withstand is conventionally 2.6 times the symmetrical
        # interrupting rating, which is the asymmetry factor for a fully
        # offset fault at the standard X/R.
        close_latch_ka=2.6 * interrupting_ka,
        interrupting_cycles=cycles,
        mechanism="spring",
        reclosing=kv <= 38.0,
        bil_kv=bil_kv,
        insulating_medium=medium,
    )


BREAKERS: dict[str, BreakerSKU] = {
    b.key: b
    for b in [
        _breaker("brk-15kv-1200a-25ka", kv=15.0, amps=1200, interrupting_ka=25.0,
                 cycles=5.0, bil_kv=95, medium="vacuum", cost_usd=28_000, lead_weeks=24),
        _breaker("brk-15kv-2000a-40ka", kv=15.0, amps=2000, interrupting_ka=40.0,
                 cycles=3.0, bil_kv=95, medium="vacuum", cost_usd=42_000, lead_weeks=28),
        _breaker("brk-38kv-1200a-31ka", kv=38.0, amps=1200, interrupting_ka=31.5,
                 cycles=3.0, bil_kv=150, medium="vacuum", cost_usd=68_000, lead_weeks=32),
        _breaker("brk-38kv-2000a-40ka", kv=38.0, amps=2000, interrupting_ka=40.0,
                 cycles=3.0, bil_kv=150, medium="vacuum", cost_usd=86_000, lead_weeks=36),
        _breaker("brk-145kv-2000a-40ka", kv=145.0, amps=2000, interrupting_ka=40.0,
                 cycles=3.0, bil_kv=650, medium="SF6", cost_usd=215_000, lead_weeks=60),
        _breaker("brk-245kv-3000a-50ka", kv=245.0, amps=3000, interrupting_ka=50.0,
                 cycles=2.0, bil_kv=900, medium="SF6", cost_usd=395_000, lead_weeks=78),
        _breaker("brk-362kv-3000a-63ka", kv=362.0, amps=3000, interrupting_ka=63.0,
                 cycles=2.0, bil_kv=1300, medium="SF6", cost_usd=640_000, lead_weeks=96),
    ]
}


# --------------------------------------------------------------------------
# Reclosers
# --------------------------------------------------------------------------

RECLOSERS: dict[str, RecloserSKU] = {
    r.key: r
    for r in [
        RecloserSKU(
            key="rec-15kv-560a",
            sku_class=SKUClass.RECLOSER,
            provenance=_SWITCHGEAR_PROV,
            model="rec-15kv-560a",
            cost=_cost(24_000, "each", 20, _COST_SOURCE),
            voltage_class_kv=15.0,
            continuous_a=560,
            interrupting_ka=12.5,
            fast_operations=2,
            delayed_operations=2,
            # The first dead time is the one that matters: 0.5 s is far
            # shorter than any inverter can reliably detect an island in,
            # which is the whole argument for direct transfer trip.
            reclose_intervals_s=(0.5, 5.0, 15.0),
            control="electronic",
        ),
        RecloserSKU(
            key="rec-27kv-800a",
            sku_class=SKUClass.RECLOSER,
            provenance=_SWITCHGEAR_PROV,
            model="rec-27kv-800a",
            cost=_cost(38_000, "each", 24, _COST_SOURCE),
            voltage_class_kv=27.0,
            continuous_a=800,
            interrupting_ka=12.5,
            fast_operations=1,
            delayed_operations=3,
            reclose_intervals_s=(2.0, 15.0, 30.0),
            control="electronic",
        ),
        RecloserSKU(
            key="rec-38kv-800a-no-fast",
            sku_class=SKUClass.RECLOSER,
            provenance=_SWITCHGEAR_PROV,
            model="rec-38kv-800a-no-fast",
            cost=_cost(52_000, "each", 28, _COST_SOURCE),
            voltage_class_kv=38.0,
            continuous_a=800,
            interrupting_ka=16.0,
            # Fast operations disabled, which is what a utility does when a
            # generator is connected downstream and reclosing into an island
            # is the risk being managed.
            fast_operations=0,
            delayed_operations=3,
            reclose_intervals_s=(5.0, 15.0, 30.0),
            control="electronic",
        ),
    ]
}


# --------------------------------------------------------------------------
# Fuses
# --------------------------------------------------------------------------

def _k_link(rating_a: float, *, kv: float, interrupting_ka: float) -> FuseSKU:
    """Build a K-link record from the family fit.

    The coefficient follows from the rating and the family exponent: the
    curve is ``t = k I^-n`` with ``n`` fixed, so a link that melts in 10 s at
    twice its rating fixes ``k = 10 (2 I_rated)^n``.
    """
    min_melt_k = 10.0 * (2.0 * rating_a) ** K_LINK_EXPONENT
    return FuseSKU(
        key=f"fuse-{rating_a:g}k-{kv:g}kv",
        sku_class=SKUClass.FUSE,
        provenance=_SWITCHGEAR_PROV,
        model=f"{rating_a:g}K",
        cost=_cost(140.0 + 1.2 * rating_a, "each", 4, _COST_SOURCE),
        voltage_class_kv=kv,
        rated_a=rating_a,
        link_type="K",
        interrupting_ka=interrupting_ka,
        min_melt_coefficient=min_melt_k,
        min_melt_exponent=K_LINK_EXPONENT,
        total_clear_coefficient=min_melt_k * _TOTAL_CLEAR_FACTOR,
        total_clear_exponent=K_LINK_EXPONENT,
        speed_ratio=7.0,
    )


FUSES: dict[str, FuseSKU] = {
    f.key: f
    for f in [
        _k_link(25, kv=15.0, interrupting_ka=10.0),
        _k_link(40, kv=15.0, interrupting_ka=10.0),
        _k_link(65, kv=15.0, interrupting_ka=10.0),
        _k_link(100, kv=15.0, interrupting_ka=10.0),
        _k_link(140, kv=15.0, interrupting_ka=10.0),
        _k_link(200, kv=15.0, interrupting_ka=10.0),
        _k_link(65, kv=27.0, interrupting_ka=8.0),
        _k_link(100, kv=38.0, interrupting_ka=8.0),
    ]
}


# --------------------------------------------------------------------------
# Relays
# --------------------------------------------------------------------------

RELAYS: dict[str, RelaySKU] = {
    r.key: r
    for r in [
        RelaySKU(
            key="relay-feeder-basic",
            sku_class=SKUClass.RELAY,
            provenance=_RELAY_PROV,
            model="feeder overcurrent",
            cost=_cost(4_200, "each", 16, _COST_SOURCE),
            # Overcurrent only. Adequate for a radial feeder and *not*
            # adequate for an interconnection that needs directionality,
            # which is the point of carrying the element list.
            elements=(50, 51),
            curve_standards=("IEEE C37.112", "IEC 60255-151"),
            communications=("DNP3",),
            inputs=4,
            outputs=4,
        ),
        RelaySKU(
            key="relay-interconnection-1547",
            sku_class=SKUClass.RELAY,
            provenance=_RELAY_PROV,
            model="interconnection protection",
            cost=_cost(9_800, "each", 20, _COST_SOURCE),
            # The element complement IEEE 1547 clause 6 effectively requires
            # of a utility-interactive interconnection: over/under voltage
            # and frequency, directional power for reverse-flow detection,
            # and synchronism check for reconnection.
            elements=(25, 27, 32, 50, 51, 59, 81),
            curve_standards=("IEEE C37.112", "IEC 60255-151"),
            communications=("DNP3", "IEC 61850", "Mirrored Bits"),
            inputs=8,
            outputs=8,
        ),
        RelaySKU(
            key="relay-generator-full",
            sku_class=SKUClass.RELAY,
            provenance=_RELAY_PROV,
            model="generator protection",
            cost=_cost(18_500, "each", 24, _COST_SOURCE),
            # What a synchronous machine needs and an inverter does not:
            # differential, loss of field, negative sequence, out of step.
            elements=(21, 25, 27, 32, 40, 46, 50, 51, 59, 67, 78, 81, 87),
            curve_standards=("IEEE C37.112", "IEC 60255-151"),
            communications=("DNP3", "IEC 61850", "Mirrored Bits"),
            inputs=16,
            outputs=16,
        ),
        RelaySKU(
            key="relay-iec-only",
            sku_class=SKUClass.RELAY,
            provenance=_RELAY_PROV,
            model="IEC curve library only",
            cost=_cost(6_400, "each", 18, _COST_SOURCE),
            elements=(50, 51, 67),
            # One standard's curves only, which is a real constraint: a
            # coordination study that assumed an IEEE characteristic cannot
            # be implemented on this relay and has to be redone.
            curve_standards=("IEC 60255-151",),
            communications=("IEC 61850",),
            inputs=8,
            outputs=6,
        ),
    ]
}


# --------------------------------------------------------------------------
# Instrument transformers
# --------------------------------------------------------------------------

INSTRUMENT_TRANSFORMERS: dict[str, InstrumentTransformerSKU] = {
    t.key: t
    for t in [
        InstrumentTransformerSKU(
            key="ct-protection-2000-5",
            sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
            provenance=_CT_PROV,
            model="protection CT",
            cost=_cost(2_800, "each", 20, _COST_SOURCE),
            kind="current",
            ratio="2000:5",
            accuracy_class="C800",
            burden_va=800.0,
            # Will reproduce 20x rated current without saturating, which is
            # what a relay needs and a metering CT cannot do.
            saturation_factor=20.0,
            voltage_class_kv=38.0,
            revenue_grade=False,
        ),
        InstrumentTransformerSKU(
            key="ct-metering-2000-5",
            sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
            provenance=_CT_PROV,
            model="revenue metering CT",
            cost=_cost(5_600, "each", 24, _COST_SOURCE),
            kind="current",
            ratio="2000:5",
            accuracy_class="0.15S",
            burden_va=15.0,
            # Accurate at load current and saturates in a fault, which is the
            # opposite trade from the protection CT above. A plant that uses
            # one part for both duties has got one of them wrong.
            saturation_factor=2.0,
            voltage_class_kv=38.0,
            revenue_grade=True,
        ),
        InstrumentTransformerSKU(
            key="vt-34500-120",
            sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
            provenance=_CT_PROV,
            model="voltage transformer",
            cost=_cost(4_100, "each", 22, _COST_SOURCE),
            kind="voltage",
            ratio="34500:120",
            accuracy_class="0.3",
            burden_va=200.0,
            voltage_class_kv=38.0,
            revenue_grade=True,
        ),
    ]
}


def breaker_records() -> tuple[BreakerSKU, ...]:
    return tuple(BREAKERS.values())


def recloser_records() -> tuple[RecloserSKU, ...]:
    return tuple(RECLOSERS.values())


def fuse_records() -> tuple[FuseSKU, ...]:
    return tuple(FUSES.values())


def relay_records() -> tuple[RelaySKU, ...]:
    return tuple(RELAYS.values())


def instrument_transformer_records() -> tuple[InstrumentTransformerSKU, ...]:
    return tuple(INSTRUMENT_TRANSFORMERS.values())

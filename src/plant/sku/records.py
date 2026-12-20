"""What a part is, where its numbers came from, and when they stopped being true.

Every loss and every dollar in this package is supposed to come from a part
rather than from a percentage. That only works if a part is a record with
provenance attached, because the alternative - a number typed into a model
once - is indistinguishable from a guess six months later.

So three things are declared here and carried everywhere:

**The record is frozen and typed.** A :class:`ModuleSKU` carries the eleven
single-diode parameters the CEC publishes, in the CEC's units, under the
CEC's names. No rescaling at ingestion: ``adjust_pct`` is a percent because
the source column is a percent, and the one place that converts it is the
function that needs it in fractional form.

**Provenance is not optional.** :class:`Provenance` records which list the
record came from, which revision of that list, the date the list assigned to
this part, and the date the file was retrieved. A record cannot be
constructed without it. This is the difference between "a 2500 kVA
transformer with 2.05 kW of no-load loss" and "a 2500 kVA transformer with
2.05 kW of no-load loss, which is a representative value for a unit built to
the DOE efficiency rule and not a quote from a manufacturer".

**Staleness is computed, not assumed - and is often unknowable.** Product
lines turn over annually. A CEC inverter listed in 2018 is not a part anyone
can buy in 2026, and a model built on it will report an efficiency curve for a
product that left the market during the previous administration.
:meth:`SKU.staleness` returns where a record sits against a
:class:`StalenessPolicy`, and it takes ``asof`` as an argument rather than
reading the clock, because a study that reports a different answer tomorrow is
not reproducible.

The fourth state, :attr:`Staleness.UNDATED`, exists because the source data
forced it. The CEC module list as redistributed by SAM stamps every one of its
21,677 rows with the same ``Date`` and the same ``Version`` - the date the file
was exported, not the date each part was listed - and 43% of the inverter list
carries ``NaN`` in its date column. Neither can be aged. Reporting that as
"fresh" would be a lie in the flattering direction and reporting it as "stale"
would be a lie in the other, so it is reported as what it is. See
:mod:`plant.sku.cec`, which detects the condition rather than assuming it.

**On redistribution.** The CEC lists are public records published by the
California Energy Commission and redistributed in the SAM libraries, so they
are fetched and cached. Manufacturer datasheets are generally not, and
nothing in this package vendors one. Where a part class has no public list -
transformers, conductors, switchgear - the shipped table is assembled from
standards (DOE efficiency rules, NEC Chapter 9, IEEE C57) and is marked
``representative``, which means *a plausible part of that class*, not the
part in anyone's yard. See :mod:`plant.sku.passive`.

References
----------
California Energy Commission, *Solar Equipment Lists* (modules and
inverters), as redistributed in NREL SAM ``deploy/libraries``.

De Soto, W., Klein, S. A., Beckman, W. A. (2006). "Improvement and validation
of a model for photovoltaic array performance." *Solar Energy* 80(1), 78-88.

King, D. L., Gonzalez, S., Galbraith, G. M., Boyson, W. E. (2007).
*Performance Model for Grid-Connected Photovoltaic Inverters*. SAND2007-5036.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

import numpy as np

__all__ = [
    "SKUClass",
    "Staleness",
    "StalenessPolicy",
    "DEFAULT_STALENESS",
    "Provenance",
    "SKU",
    "CostBand",
    "Confidence",
    "CONFIDENCE_SPREAD",
    "ModuleSKU",
    "InverterSKU",
    "TransformerSKU",
    "ConductorSKU",
    "BreakerSKU",
    "RecloserSKU",
    "FuseSKU",
    "RelaySKU",
    "InstrumentTransformerSKU",
    "TrackerSKU",
    "RotatingMachineSKU",
    "ElectrochemicalStackSKU",
    "WindTurbineSKU",
    "SolarCollectorSKU",
    "TroughCollectorSKU",
    "TroughReceiverSKU",
]


class SKUClass(StrEnum):
    """The part classes the resolver knows how to look up.

    The split is by what the part *does to the model*, not by where it sits
    in the single line. A combiner and a recloser are both switchgear to a
    procurement system; to a loss model one is a parallel connection point
    with contact resistance and the other is an interrupting device with a
    time-current curve, so they are separate classes here.
    """

    MODULE = "module"
    INVERTER = "inverter"
    TRANSFORMER = "transformer"
    CONDUCTOR = "conductor"
    TRACKER = "tracker"
    COMBINER = "combiner"
    SWITCHGEAR = "switchgear"
    RELAY = "relay"
    BREAKER = "breaker"
    RECLOSER = "recloser"
    FUSE = "fuse"
    INSTRUMENT_TRANSFORMER = "instrument_transformer"
    TURBINE = "turbine"
    PUMP = "pump"
    COMPRESSOR = "compressor"
    ELECTROLYZER = "electrolyzer"
    FUEL_CELL = "fuel_cell"
    HELIOSTAT = "heliostat"
    RECEIVER = "receiver"
    FOUNDATION = "foundation"
    WIND_TURBINE = "wind_turbine"
    SOLAR_COLLECTOR = "solar_collector"
    TROUGH_COLLECTOR = "trough_collector"
    TROUGH_RECEIVER = "trough_receiver"


class Staleness(StrEnum):
    """How much to trust a record's numbers on a given date.

    Four states rather than a boolean. The interesting ones are the middle
    two: a part listed three years ago is probably still buildable but its
    price is wrong and its successor is better, which is a different situation
    from a part listed last month or one listed in 2014 - and different again
    from a part the source never dated at all.
    """

    FRESH = "fresh"
    """Within the policy's warning horizon. Use it."""

    AGING = "aging"
    """Past the warning horizon, inside the stale horizon. The physics is
    still the physics; the availability and the price are suspect."""

    STALE = "stale"
    """Past the stale horizon. Treat as a historical record, not a part. A
    design that resolves to one of these should say so in its output."""

    UNDATED = "undated"
    """The source does not date this part, so its age cannot be measured.
    Distinct from stale: a stale record is known to be old, an undated one is
    of unknown vintage, and the two call for different responses. Most of the
    CEC data lands here; see the module docstring."""


@dataclass(frozen=True)
class StalenessPolicy:
    """When a class of part stops counting as current.

    Parameters
    ----------
    warn_after_days, stale_after_days:
        Horizons measured from the record's ``listed`` date, not from the
        date the file was retrieved. Re-fetching a CEC list does not make a
        2018 inverter new; it only tells you that the CEC has not removed it.

    Notes
    -----
    The defaults differ by class and the reasoning is not symmetric. PV
    modules turn over fast - the 2019 flagship is below the 2026 entry level
    on every parameter that matters - so the horizons are short. A 2500 kVA
    pad-mount transformer built to the same DOE efficiency rule is the same
    part it was eight years ago, so its horizons are long. Conductor is
    governed by a code table that changes on the NEC cycle, which is three
    years, so the warning horizon tracks that.
    """

    warn_after_days: int
    stale_after_days: int

    def __post_init__(self) -> None:
        if self.warn_after_days <= 0 or self.stale_after_days <= 0:
            raise ValueError("staleness horizons must be positive")
        if self.stale_after_days < self.warn_after_days:
            raise ValueError(
                f"stale_after_days ({self.stale_after_days}) is before "
                f"warn_after_days ({self.warn_after_days}), which would make "
                "every aging record stale and the warning state unreachable"
            )

    def classify(self, listed: date | None, asof: date) -> Staleness:
        """Where a record listed on ``listed`` sits as of ``asof``.

        ``listed is None`` gives :attr:`Staleness.UNDATED` rather than a guess
        in either direction. See the module docstring for why that case is the
        common one rather than the exception.
        """
        if listed is None:
            return Staleness.UNDATED
        age = (asof - listed).days
        if age < self.warn_after_days:
            return Staleness.FRESH
        if age < self.stale_after_days:
            return Staleness.AGING
        return Staleness.STALE


DEFAULT_STALENESS: dict[SKUClass, StalenessPolicy] = {
    # Roughly two and five product cycles.
    SKUClass.MODULE: StalenessPolicy(warn_after_days=730, stale_after_days=1825),
    SKUClass.INVERTER: StalenessPolicy(warn_after_days=1095, stale_after_days=2555),
    # Built to a standard, not to a product roadmap.
    SKUClass.TRANSFORMER: StalenessPolicy(warn_after_days=2555, stale_after_days=5475),
    # One NEC cycle to the warning, three to stale.
    SKUClass.CONDUCTOR: StalenessPolicy(warn_after_days=1095, stale_after_days=3285),
    SKUClass.TRACKER: StalenessPolicy(warn_after_days=1095, stale_after_days=2555),
    SKUClass.COMBINER: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
    SKUClass.SWITCHGEAR: StalenessPolicy(warn_after_days=2555, stale_after_days=5475),
    # A numerical relay's hardware outlives several firmware generations, and
    # it is the firmware that carries the curve library - so the horizon is
    # shorter than the metal would suggest.
    SKUClass.RELAY: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
    SKUClass.BREAKER: StalenessPolicy(warn_after_days=2555, stale_after_days=5475),
    SKUClass.RECLOSER: StalenessPolicy(warn_after_days=2190, stale_after_days=4380),
    # A fuse link is a fuse link. The curve has not changed in decades.
    SKUClass.FUSE: StalenessPolicy(warn_after_days=3650, stale_after_days=7300),
    SKUClass.INSTRUMENT_TRANSFORMER: StalenessPolicy(
        warn_after_days=2555, stale_after_days=5475
    ),
    # Rotating machinery is engineered per project and the catalogue entry is
    # a class representative rather than a product.
    SKUClass.TURBINE: StalenessPolicy(warn_after_days=3650, stale_after_days=7300),
    SKUClass.PUMP: StalenessPolicy(warn_after_days=3650, stale_after_days=7300),
    SKUClass.COMPRESSOR: StalenessPolicy(warn_after_days=3650, stale_after_days=7300),
    # The two classes moving fastest in the whole database: electrolyzer and
    # fuel cell cost and performance have changed materially year on year, so
    # a two-year-old entry is already suspect.
    SKUClass.ELECTROLYZER: StalenessPolicy(warn_after_days=365, stale_after_days=1095),
    SKUClass.FUEL_CELL: StalenessPolicy(warn_after_days=365, stale_after_days=1095),
    SKUClass.HELIOSTAT: StalenessPolicy(warn_after_days=1095, stale_after_days=2555),
    SKUClass.RECEIVER: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
    SKUClass.FOUNDATION: StalenessPolicy(warn_after_days=3650, stale_after_days=7300),
    # Wind turbine product lines turn over on roughly a five-year cycle and
    # the rotor keeps growing; a ten-year-old model is not buildable.
    SKUClass.WIND_TURBINE: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
    # Solar thermal collectors are certified to a test standard and the
    # certification carries its own date, which is what the staleness is
    # measured from.
    SKUClass.SOLAR_COLLECTOR: StalenessPolicy(
        warn_after_days=2555, stale_after_days=5475
    ),
    # Trough collectors and receivers are a small, slow-moving field: the
    # Luz LS-2 in SAM's library was built in the 1980s and is still the
    # reference geometry.
    SKUClass.TROUGH_COLLECTOR: StalenessPolicy(
        warn_after_days=5475, stale_after_days=10950
    ),
    SKUClass.TROUGH_RECEIVER: StalenessPolicy(
        warn_after_days=3650, stale_after_days=7300
    ),
}


@dataclass(frozen=True)
class Provenance:
    """Where a record's numbers came from, and whether they can be shipped.

    Parameters
    ----------
    source:
        Human-readable name of the list or standard. ``"CEC Modules"``,
        ``"NEC 2023 Chapter 9 Table 9"``, ``"DOE 10 CFR 431 Subpart K"``.
    source_version:
        The revision of that source. For the CEC lists this is the ``Version``
        column, which SAM stamps per row - different rows of the same file
        genuinely carry different versions, because the list is amended in
        place.
    listed:
        The date the source assigned to **this part**, and the date staleness
        is measured from. ``None`` when the source does not date its parts
        individually, which is the usual case - see ``date_basis``.
    exported:
        The date the source file was produced, where the file carries one.
        This bounds a part's age from below and says nothing else about it: a
        file exported last week can be a verbatim re-export of a list that has
        not been touched in four years.
    date_basis:
        What the source's date column actually means, as determined at
        ingestion: ``"listed"`` when the dates vary across rows and therefore
        belong to the parts, ``"exported"`` when every row carries the same
        date and it therefore belongs to the file, ``"unknown"`` when the
        column is absent or unparseable. This field is why a staleness report
        can say *why* a record cannot be aged.
    retrieved:
        The date the file was fetched. Distinct from both of the above and
        much less interesting: it says when the cache was filled.
    sha256:
        Digest of the source file, so a disagreement between two runs can be
        traced to the data rather than argued about.
    representative:
        ``True`` when the numbers are a plausible value for the class rather
        than a quote for a specific part. Everything derived from a
        representative record inherits the flag, and a report that prints a
        representative number as a specification is a bug.
    redistributable:
        ``True`` when the source permits redistribution. Nothing with
        ``False`` is ever written into this repository; it is fetched into
        the local cache and stays there.
    url:
        Where it was fetched from, when it was fetched.
    """

    source: str
    source_version: str = ""
    listed: date | None = None
    exported: date | None = None
    date_basis: str = "listed"
    retrieved: date | None = None
    sha256: str = ""
    representative: bool = False
    redistributable: bool = True
    url: str = ""

    def cite(self) -> str:
        """One line naming the source, suitable for a figure caption."""
        parts = [self.source]
        if self.source_version:
            parts.append(f"v{self.source_version}")
        if self.listed is not None:
            parts.append(f"listed {self.listed.isoformat()}")
        elif self.exported is not None:
            parts.append(f"file exported {self.exported.isoformat()}, parts undated")
        if self.representative:
            parts.append("representative")
        return ", ".join(parts)


class Confidence(StrEnum):
    """How much a price is worth believing, and what spread that implies.

    Every public source of equipment cost publishes a *range*, and collapsing
    one to a point is how an estimate acquires fake precision. The confidence
    level is what says which kind of number is in hand, and
    :meth:`CostBand.around` uses it to set a default spread when only a
    midpoint is known.
    """

    QUOTED = "quoted"
    """A real quotation for a real part. Spread is the quote's own validity
    window, typically a few per cent, and it expires."""

    BUDGETARY = "budgetary"
    """A vendor's order-of-magnitude figure, or a recent comparable project.
    Conventionally +/-25%."""

    BENCHMARK = "benchmark"
    """From a published cost study - the NREL benchmarks, the ATB, Lazard.
    These publish ranges directly, so a band from one should carry the
    source's own low and high rather than a default spread."""

    INDICATIVE = "indicative"
    """An order of magnitude. +/-50%, and a number that should not appear in
    a decision without saying so."""


#: Default half-width by confidence, as a fraction of the midpoint. Used only
#: by :meth:`CostBand.around`, and only when the source does not publish its
#: own range - which is the case a band should be least comfortable with.
CONFIDENCE_SPREAD: dict[Confidence, float] = {
    Confidence.QUOTED: 0.05,
    Confidence.BUDGETARY: 0.25,
    Confidence.BENCHMARK: 0.30,
    Confidence.INDICATIVE: 0.50,
}


@dataclass(frozen=True)
class CostBand:
    """What a part costs, as the range it actually is.

    **This is a band rather than a point on purpose, and it is the central
    type of the cost side of the database.** There is no public SKU-level
    price list for any equipment class in this package - not one. Prices
    exist at technology level with published ranges (the NREL ATB's
    conservative, moderate and advanced cases; the NREL cost benchmarks'
    low-mid-high; Lazard's unsubsidised range), or as a vendor's budgetary
    figure with a stated tolerance. A point estimate is therefore always a
    range that somebody collapsed, and collapsing it inside the library would
    throw away the only honest thing about it.

    So the band travels, and :attr:`spread` is a number a reader can act on:
    a capital estimate built from parts whose bands are each +/-40% does not
    become precise by being summed.

    Parameters
    ----------
    low, mid, high:
        In ``currency``, for one ``basis`` unit. ``mid`` is the point a
        single-number answer would use, and is not required to be the
        midpoint of the other two - cost distributions are right-skewed,
        because a project can cost much more than expected and not much
        less.
    basis:
        What the amount buys: ``"each"``, ``"per_kva"``, ``"per_m"``,
        ``"per_kw"``, ``"per_kwh"``.
    year:
        The cost year. Required: an undated cost is a number with no meaning.
    scope:
        ``"equipment"`` is the bare part; ``"installed"`` adds labour,
        foundation and commissioning, typically 1.4 to 2.2 times equipment
        for substation plant. Mixing the two across a capital stack is the
        most common way an estimate comes out 40% low.
    lead_time_weeks_low, lead_time_weeks_high:
        A range, for the same reason the price is: a 245 kV breaker quoted
        at 78 weeks is quoted at 60 to 96 depending on the quarter, and for
        the high-voltage items the schedule binds before the budget does.
    confidence, source:
        What kind of number this is and where it came from. Both required.
    """

    low: float
    mid: float
    high: float
    basis: str
    year: int
    confidence: Confidence
    source: str
    currency: str = "USD"
    scope: str = "equipment"
    lead_time_weeks_low: float | None = None
    lead_time_weeks_high: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.low <= self.mid <= self.high:
            raise ValueError(
                f"cost band [{self.low}, {self.mid}, {self.high}] is not ordered "
                "and non-negative. A midpoint outside its own band is the kind "
                "of error that survives every later check."
            )
        if not self.source:
            raise ValueError(
                "a CostBand needs a source. An untraceable price is a number "
                "with no meaning, and it will be quoted anyway."
            )
        if self.scope not in {"equipment", "installed"}:
            raise ValueError(
                f"scope must be 'equipment' or 'installed', not {self.scope!r}. "
                "Mixing the two across a capital stack is the usual way an "
                "estimate comes out low."
            )
        lead = (self.lead_time_weeks_low, self.lead_time_weeks_high)
        if (lead[0] is None) != (lead[1] is None):
            raise ValueError(
                "a lead time needs both ends or neither. Half a lead-time band "
                "reads as a point estimate to every caller that checks only "
                "one end."
            )
        if lead[0] is not None and not 0.0 <= lead[0] <= lead[1]:
            raise ValueError(
                f"lead time [{lead[0]}, {lead[1]}] is not ordered and "
                "non-negative."
            )

    @classmethod
    def around(
        cls,
        mid: float,
        *,
        basis: str,
        year: int,
        source: str,
        confidence: Confidence = Confidence.BUDGETARY,
        spread: float | None = None,
        scope: str = "equipment",
        currency: str = "USD",
        lead_time_weeks: float | None = None,
        lead_time_spread: float = 0.25,
    ) -> CostBand:
        """A band from a midpoint and a stated spread.

        For the common case where a source gives one number and a tolerance
        rather than a range. The spread comes from the confidence level if
        not given, so that a point estimate cannot enter the database
        pretending to be exact - the worst it can do is enter as a
        conventional +/-25%, labelled.
        """
        half = CONFIDENCE_SPREAD[confidence] if spread is None else spread
        lead_low = lead_high = None
        if lead_time_weeks is not None:
            lead_low = lead_time_weeks * (1.0 - lead_time_spread)
            lead_high = lead_time_weeks * (1.0 + lead_time_spread)
        return cls(
            low=mid * (1.0 - half),
            mid=mid,
            high=mid * (1.0 + half),
            basis=basis,
            year=year,
            confidence=confidence,
            source=source,
            currency=currency,
            scope=scope,
            lead_time_weeks_low=lead_low,
            lead_time_weeks_high=lead_high,
        )

    # -- reading the band ------------------------------------------------
    @property
    def amount(self) -> float:
        """The midpoint, for callers that want one number.

        Named ``amount`` so that a point-estimate call site reads the same as
        it did before bands existed - but every such call site is discarding
        :attr:`spread`, and the property exists to make that a visible choice
        rather than the only option.
        """
        return self.mid

    @property
    def spread(self) -> float:
        """``high / low - 1``: the ratio between the ends of the band.

        Note that this is **not** the plus-or-minus figure a source quotes: a
        band stated as +/-35% has a spread of 108%, because 1.35/0.65 is
        2.08. Both are correct and they are easy to confuse, so
        :attr:`half_width` is the one reports print and this one is the ratio
        a cost model multiplies by.
        """
        return self.high / self.low - 1.0 if self.low > 0 else float("inf")

    @property
    def half_width(self) -> float:
        """The plus-or-minus figure, as a fraction of the midpoint.

        What a source means when it says "+/-25%", and what a report should
        print. Above about 0.4 the estimate is an order-of-magnitude
        statement whatever its decimal places suggest.
        """
        return (self.high - self.low) / (2.0 * self.mid) if self.mid > 0 else float("inf")

    @property
    def lead_time_weeks(self) -> float | None:
        """Midpoint lead time, where one is recorded."""
        if self.lead_time_weeks_low is None or self.lead_time_weeks_high is None:
            return None
        return 0.5 * (self.lead_time_weeks_low + self.lead_time_weeks_high)

    def at(self, position: float) -> float:
        """Linear interpolation across the band. 0 is low, 0.5 mid, 1 high.

        For running a capital estimate at a consistent position across every
        part - which is the right way to build a pessimistic case, rather
        than taking the high end of the one item somebody happens to be
        worried about.
        """
        if not 0.0 <= position <= 1.0:
            raise ValueError("position must be in [0, 1]")
        if position <= 0.5:
            return self.low + (self.mid - self.low) * (position / 0.5)
        return self.mid + (self.high - self.mid) * ((position - 0.5) / 0.5)

    def escalate(self, to_year: int, *, index: dict[int, float]) -> CostBand:
        """Move the whole band to another year using an explicit index.

        The index is an argument and has no default. A general inflation
        figure is the wrong deflator for electrical plant - the producer
        price index for power transformers moved more than twice general
        inflation between 2021 and 2024 - and picking one silently would
        bury the single largest assumption in a capital estimate.
        """
        for year in (self.year, to_year):
            if year not in index:
                raise KeyError(
                    f"the index has no value for {year}; it covers "
                    f"{sorted(index)}. Escalating across a gap would be "
                    "interpolating the assumption that matters most."
                )
        factor = index[to_year] / index[self.year]
        # A quote is precise because it is dated. Push it through an index
        # and the precision goes with the date: what comes out is a budgetary
        # number carrying a vendor's name, which is a different claim. Every
        # other confidence level survives, because escalating a benchmark
        # leaves it a benchmark.
        confidence = (
            Confidence.BUDGETARY
            if self.confidence is Confidence.QUOTED and factor != 1.0
            else self.confidence
        )
        return CostBand(
            low=self.low * factor,
            mid=self.mid * factor,
            high=self.high * factor,
            basis=self.basis,
            year=to_year,
            confidence=confidence,
            source=(
                self.source
                if factor == 1.0
                else f"{self.source}, escalated from {self.year} by {factor:.3f}"
            ),
            currency=self.currency,
            scope=self.scope,
            lead_time_weeks_low=self.lead_time_weeks_low,
            lead_time_weeks_high=self.lead_time_weeks_high,
        )

    def describe(self) -> str:
        lead = ""
        if self.lead_time_weeks_low is not None:
            lead = (
                f", {self.lead_time_weeks_low:.0f}-"
                f"{self.lead_time_weeks_high:.0f} week lead"
            )
        return (
            f"{self.currency} {self.low:,.0f}-{self.mid:,.0f}-{self.high:,.0f} "
            f"{self.basis} ({self.year}, {self.scope}, {self.confidence}, "
            f"+/-{100 * self.half_width:.0f}%{lead})"
        )


@dataclass(frozen=True)
class SKU:
    """A part: an identity, a class, and the provenance of its numbers.

    Parameters
    ----------
    key:
        Unique within a class. For the CEC lists this is the ``Name`` column
        verbatim, including its spaces and its punctuation, because that is
        the string a SAM user will recognize and any normalization of it is a
        second identifier to keep in sync.
    manufacturer, model:
        Split out where the source splits them. The CEC inverter list does
        not, so ``model`` carries the whole name and ``manufacturer`` is
        parsed from the prefix where it is unambiguous.
    """

    key: str
    sku_class: SKUClass
    provenance: Provenance
    manufacturer: str = ""
    model: str = ""
    cost: CostBand | None = None

    def staleness(
        self, asof: date, policy: StalenessPolicy | None = None
    ) -> Staleness:
        """Where this record sits as of ``asof``.

        ``asof`` is required. Reading the clock here would make every study
        that resolves a part report a different answer depending on the day
        it was run, which is exactly the failure the suite's reproducibility
        convention exists to prevent.
        """
        policy = policy or DEFAULT_STALENESS[self.sku_class]
        return policy.classify(self.provenance.listed, asof)

    def describe(self, asof: date | None = None) -> str:
        """Identity, provenance and - if ``asof`` is given - staleness."""
        lines = [f"{self.key}  [{self.sku_class}]", f"  source: {self.provenance.cite()}"]
        if asof is not None:
            lines.append(f"  as of {asof.isoformat()}: {self.staleness(asof)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ModuleSKU(SKU):
    """A PV module, as the CEC six-parameter model describes it.

    The parameter names and units follow the CEC list exactly. In
    particular:

    - ``alpha_sc`` is A/K and ``beta_oc`` is V/K: absolute, not relative.
      The CEC publishes absolute temperature coefficients for current and
      voltage and a relative one for power, which is inconsistent and is the
      source's inconsistency, not this package's.
    - ``gamma_pmp`` is %/K.
    - ``adjust_pct`` is the CEC's ``Adjust``, a percent. It corrects
      ``alpha_sc`` for the fact that the six-parameter model fits
      short-circuit current and maximum-power temperature behavior with the
      same coefficient and cannot satisfy both. See
      :func:`plant.convert.single_diode.calcparams_cec`.
    - ``a_ref`` is the modified ideality factor ``n * N_s * k * T_ref / q``
      in volts, not the dimensionless ``n``.

    ``stc_w`` and ``ptc_w`` are carried for cross-checking: a conversion
    stack that does not reproduce ``stc_w`` at 1000 W/m2 and 25 C from the
    single-diode parameters has a bug, and that is a test rather than a
    comment. See ``tests/test_single_diode.py``.
    """

    technology: str = ""
    bifacial: bool = False
    stc_w: float = 0.0
    ptc_w: float = 0.0
    area_m2: float = 0.0
    length_m: float = 0.0
    width_m: float = 0.0
    n_cells_series: int = 0
    i_sc_ref: float = 0.0
    v_oc_ref: float = 0.0
    i_mp_ref: float = 0.0
    v_mp_ref: float = 0.0
    alpha_sc: float = 0.0
    beta_oc: float = 0.0
    gamma_pmp: float = 0.0
    t_noct_c: float = 0.0
    a_ref: float = 0.0
    i_l_ref: float = 0.0
    i_o_ref: float = 0.0
    r_s: float = 0.0
    r_sh_ref: float = 0.0
    adjust_pct: float = 0.0
    bipv: bool = False

    @property
    def efficiency_stc(self) -> float:
        """Module efficiency at STC, from nameplate and aperture area.

        Computed rather than carried: the CEC list publishes both ``STC`` and
        ``A_c``, and a third column that could disagree with their ratio is a
        column that will.
        """
        if self.area_m2 <= 0:
            raise ValueError(f"{self.key}: no aperture area, cannot compute efficiency")
        return self.stc_w / (self.area_m2 * 1000.0)


@dataclass(frozen=True)
class InverterSKU(SKU):
    """An inverter, as the Sandia performance model describes it.

    The Sandia model is an empirical fit, not a circuit: ``c0`` through
    ``c3`` have no physical interpretation and extrapolating outside the
    fitted range is meaningless rather than merely inaccurate. The MPPT
    window is the hard constraint that matters for plant design, and it is
    why :mod:`plant.electrical` computes clipping against ``mppt_low`` and
    ``mppt_high`` rather than against a DC/AC ratio.

    Parameters
    ----------
    paco_w:
        AC power rating. The nameplate.
    pdco_w:
        DC power at which ``paco_w`` is reached, at ``vdco_v``.
    vdco_v:
        DC voltage at which the ``c`` coefficients were fitted.
    pso_w:
        DC power required to start inverting. Below this the unit consumes
        ``pnt_w`` instead of producing.
    pnt_w:
        Night tare: self-consumption when not inverting. Small per unit and
        not small across a 300 MW plant over 4,000 dark hours.
    mppt_low_v, mppt_high_v:
        The tracking window. A string designed outside it does not produce
        less, it produces nothing, and this is the error that a DC/AC ratio
        cannot express.
    vdc_max_v, idc_max_a:
        Absolute limits, distinct from the MPPT window. ``vdc_max_v`` is what
        sizes a string against cold-morning open-circuit voltage.
    """

    vac_v: float = 0.0
    paco_w: float = 0.0
    pdco_w: float = 0.0
    vdco_v: float = 0.0
    pso_w: float = 0.0
    c0: float = 0.0
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    pnt_w: float = 0.0
    vdc_max_v: float = 0.0
    idc_max_a: float = 0.0
    mppt_low_v: float = 0.0
    mppt_high_v: float = 0.0
    hybrid: bool = False

    @property
    def nominal_efficiency(self) -> float:
        """``paco_w / pdco_w``: the efficiency at the rating point only.

        Not the CEC weighted efficiency and not the peak. The curve from
        :func:`plant.convert.inverter.sandia` is the thing to use; this is
        a sanity check on the record.
        """
        if self.pdco_w <= 0:
            raise ValueError(f"{self.key}: no pdco, cannot compute efficiency")
        return self.paco_w / self.pdco_w

    @property
    def night_tare_mwh_per_year(self) -> float:
        """Self-consumption over 4,000 dark hours, in MWh.

        4,000 h is a round number for a mid-latitude site and is stated
        rather than derived because this property exists to make the quantity
        visible, not to be the final word on it. The hour count a real study
        uses comes from the resource time series.
        """
        return self.pnt_w * 4000.0 / 1e6


@dataclass(frozen=True)
class TransformerSKU(SKU):
    """A transformer, with its two losses separated.

    This is the class SAM has no equivalent of, and the reason it matters is
    arithmetic rather than subtle. The 2500 kVA pad-mount in
    :mod:`plant.sku.passive` has 2.05 kW of no-load loss, so it burns
    ``2.05 kW x 8760 h = 18 MWh`` every year whether the plant generates or
    not. Across twenty pad-mounts on a 100 MW plant that is 359 MWh/yr, which
    at $35/MWh is $12,600/yr, which over a 30-year life at an 8% discount rate
    is about $142,000 of present value that a flat "transformer efficiency
    99%" derate does not locate anywhere.

    Load loss, by contrast, scales with the square of loading, so it is
    small at the hours when a PV plant is at 15% of rating and large at the
    few hundred hours near the POI limit. Keeping them separate is what lets
    the loss waterfall say *which* and *when*.

    Parameters
    ----------
    kva:
        Base rating. For an ONAN/ONAF unit this is the ONAN rating and
        ``kva_forced`` is the fan-cooled rating; impedance and losses are on
        the ONAN base.
    pct_z:
        Impedance on the ``kva`` base, in percent.
    no_load_loss_w:
        Core loss. Constant with loading, varies with voltage and
        temperature - both ignored here, which is a documented omission
        rather than an oversight.
    load_loss_w:
        Total loss at rated loading minus no-load loss: ``I2R`` in the
        windings plus stray and eddy loss in the tank and clamps.
    stray_fraction:
        The share of ``load_loss_w`` that is stray rather than ``I2R``. It
        matters only for the temperature correction, where the two move in
        opposite directions: ``I2R`` rises with winding temperature and stray
        loss falls. 0.1-0.2 is typical for a distribution unit.

    Notes
    -----
    ``X/R`` is deliberately **not** a field. It is determined by ``pct_z``
    and ``load_loss_w``: the resistive component is
    ``R% = 100 * load_loss_w / (kva * 1000)`` and the reactive one is
    ``X% = sqrt(Z% ** 2 - R% ** 2)``. A datasheet that prints all three
    prints one of them redundantly, and a record that stores all three has a
    field that can contradict the other two. See :attr:`x_over_r`.
    """

    kva: float = 0.0
    kva_forced: float = 0.0
    primary_kv: float = 0.0
    secondary_kv: float = 0.0
    pct_z: float = 0.0
    no_load_loss_w: float = 0.0
    load_loss_w: float = 0.0
    stray_fraction: float = 0.15
    vector_group: str = ""
    cooling: str = "ONAN"
    bil_kv: float = 0.0
    tap_range_pct: tuple[float, ...] = field(default_factory=tuple)
    winding_material: str = "Cu"

    def __post_init__(self) -> None:
        if self.kva > 0 and self.pct_z > 0 and self.load_loss_w > 0:
            if self.r_pct >= self.pct_z:
                raise ValueError(
                    f"{self.key}: load loss implies R = {self.r_pct:.3f}% on a "
                    f"{self.kva:g} kVA base, which is not less than the stated "
                    f"impedance Z = {self.pct_z:.3f}%. One of the two is wrong; "
                    "X cannot be imaginary."
                )

    @property
    def max_kva(self) -> float:
        """Usable rating with cooling running: ``kva_forced`` where there is one.

        The rating a step-up is actually loaded to. A 100/133 MVA ONAN/ONAF
        unit carries 133 MVA with its fans on, and sizing a plant against the
        ONAN rating alone rejects the unit the industry would actually use —
        which it did, on this module's first run.
        """
        return self.kva_forced if self.kva_forced else self.kva

    @property
    def r_pct(self) -> float:
        """Resistive component of impedance, percent on the ``kva`` base."""
        return 100.0 * self.load_loss_w / (self.kva * 1000.0)

    @property
    def x_pct(self) -> float:
        """Reactive component of impedance, percent on the ``kva`` base."""
        return (self.pct_z**2 - self.r_pct**2) ** 0.5

    @property
    def x_over_r(self) -> float:
        """``X/R``, derived from impedance and load loss rather than stored."""
        return self.x_pct / self.r_pct

    def losses_w(self, loading_pu: float, winding_temp_c: float | None = None) -> float:
        """Total loss at a given loading.

        Parameters
        ----------
        loading_pu:
            Apparent power as a fraction of ``kva``.
        winding_temp_c:
            Winding temperature. When given, the ``I2R`` share of load loss is
            corrected by ``(K + T) / (K + T_ref)`` and the stray share by its
            inverse, per IEEE C57.12.90, with ``K = 234.5`` for copper and
            ``225`` for aluminum and ``T_ref = 85 C``. When omitted, load loss
            is used at its rated-temperature value, which understates losses
            on a hot afternoon and overstates them on a cold morning.
        """
        load = self.load_loss_w * loading_pu**2
        if winding_temp_c is not None:
            k = 234.5 if self.winding_material.upper().startswith("CU") else 225.0
            ratio = (k + winding_temp_c) / (k + 85.0)
            i2r = load * (1.0 - self.stray_fraction) * ratio
            stray = load * self.stray_fraction / ratio
            load = i2r + stray
        return self.no_load_loss_w + load

    def no_load_mwh_per_year(self, hours: float = 8760.0) -> float:
        """Core loss energy over a year, in MWh. Independent of generation."""
        return self.no_load_loss_w * hours / 1e6


@dataclass(frozen=True)
class ConductorSKU(SKU):
    """A conductor size, with resistance and reactance at a stated temperature.

    Parameters
    ----------
    size:
        AWG or kcmil as written: ``"1/0"``, ``"4/0"``, ``"500"``.
    material:
        ``"Cu"`` or ``"Al"``.
    r_ohm_per_km, x_ohm_per_km:
        At ``r_ref_temp_c`` and at 60 Hz, for the stated ``raceway``. AC
        resistance, so skin and proximity effect are already in it at that
        frequency and in that configuration - which is why the raceway is
        part of the record and not a footnote.
    ampacity_a:
        For the stated ``install_method``. See the note below.

    Notes
    -----
    **Ampacity here is the NEC value, and the NEC does not govern the whole
    plant.** Conductors inside the array - module strings, combiner outputs,
    inverter DC input - are NEC work. The MV collection circuit between the
    pad-mounts and the substation is utility work under the NESC, where the
    rating comes from a thermal calculation against soil thermal resistivity,
    burial depth, circuit spacing and load factor, and routinely lands well
    above the NEC table for the same conductor. Using ``ampacity_a`` on an MV
    feeder will undersize it. :mod:`plant.electrical` uses it for the DC side
    and flags MV segments for an IEEE 835 / Neher-McGrath calculation that is
    not implemented yet.
    """

    size: str = ""
    material: str = "Al"
    insulation: str = ""
    voltage_class_kv: float = 0.6
    r_ohm_per_km: float = 0.0
    x_ohm_per_km: float = 0.0
    r_ref_temp_c: float = 75.0
    ampacity_a: float = 0.0
    install_method: str = ""
    raceway: str = "PVC conduit"
    area_kcmil: float = 0.0
    cost_usd_per_m: float = 0.0

    def r_at(self, temp_c: float) -> float:
        """Resistance per km at ``temp_c``, in ohms.

        ``R(T) = R_ref * (K + T) / (K + T_ref)`` with ``K = 234.5`` for copper
        and ``228`` for aluminum: the resistivity-temperature relation, not a
        linear expansion about a reference. Over the 0-90 C range a
        collection circuit actually sees, the two differ by under a percent,
        but the exact form costs nothing and does not need a validity note.
        """
        k = 234.5 if self.material.upper().startswith("CU") else 228.0
        return self.r_ohm_per_km * (k + temp_c) / (k + self.r_ref_temp_c)

    def z_ohm(self, length_m: float, temp_c=None):
        """Series impedance of ``length_m`` of this conductor, in ohms.

        ``temp_c`` may be an array, in which case the result is one
        impedance per element. That is what lets the collection model run on
        a temperature series from :mod:`plant.hazard.performance` rather
        than on the single assumed value it otherwise uses - so the built
        form is ``r + 1j x`` rather than ``complex(r, x)``, which only
        accepts scalars.
        """
        r = self.r_at(temp_c) if temp_c is not None else self.r_ohm_per_km
        return (np.asarray(r) + 1j * self.x_ohm_per_km) * (length_m / 1000.0)


# ==========================================================================
# Protection and switching
# ==========================================================================


@dataclass(frozen=True)
class BreakerSKU(SKU):
    """A circuit breaker, as the interconnection study asks about it.

    The parameters that matter here are not the ones a catalogue leads with.
    A breaker's voltage and continuous rating are rarely binding on a
    generation interconnection; its **interrupting rating** against the
    available fault current is, and so is its **interrupting time**, which
    sets the coordinating interval every upstream device has to respect.

    Parameters
    ----------
    interrupting_ka:
        Symmetrical interrupting rating. The number the short-circuit study
        is run to check, and the reason adding a synchronous machine to a
        circuit can require replacing switchgear that was adequate the day
        before.
    interrupting_cycles:
        Contact parting plus arcing, in 60 Hz cycles. Three cycles is modern
        vacuum or SF6; five is older. It enters the coordinating time
        interval directly, so a five-cycle breaker upstream of a relay costs
        33 ms of margin that a three-cycle one does not.
    close_latch_ka:
        Peak momentary withstand. Distinct from interrupting rating and
        checked separately, because a breaker can be rated to carry a fault
        it cannot break.
    mechanism:
        ``"spring"``, ``"magnetic"``, ``"hydraulic"``. Decides the
        maintenance interval and the failure mode; a spring mechanism that
        has not operated in four years is the classic failure-to-trip.
    reclosing:
        Whether the breaker supports automatic reclosing. On a generation
        interconnection this is usually a *problem* rather than a feature:
        reclosing into an energized island damages machines, which is why
        the utility asks for direct transfer trip.
    bil_kv:
        Basic insulation level.
    """

    voltage_class_kv: float = 0.0
    continuous_a: float = 0.0
    interrupting_ka: float = 0.0
    close_latch_ka: float = 0.0
    interrupting_cycles: float = 3.0
    mechanism: str = "spring"
    reclosing: bool = False
    bil_kv: float = 0.0
    insulating_medium: str = "vacuum"

    @property
    def interrupting_time_s(self) -> float:
        """Interrupting time in seconds, which is what coordination uses."""
        return self.interrupting_cycles / 60.0

    def withstands(self, fault_ka: float) -> bool:
        """Whether this breaker can interrupt a stated fault current.

        Checks the interrupting rating only. The momentary withstand is a
        separate question with a separate answer, and a helper that merged
        the two would hide the case where a breaker can carry what it cannot
        break.
        """
        return fault_ka <= self.interrupting_ka


@dataclass(frozen=True)
class RecloserSKU(SKU):
    """A recloser, which is a breaker with a sequence and an opinion.

    On a distribution interconnection the utility's recloser is usually the
    device the plant has to coordinate against, and its **sequence** is as
    important as its curve: two fast operations then two delayed ones is a
    different coordination problem from one fast and three delayed, because
    the fast curve is the one a downstream fuse has to survive.

    Parameters
    ----------
    fast_operations, delayed_operations:
        The sequence. ``2`` and ``2`` is the common default.
    reclose_intervals_s:
        Dead times between operations. The first is typically short enough
        that a generator cannot have detected the island and tripped, which
        is precisely why direct transfer trip gets required.
    """

    voltage_class_kv: float = 0.0
    continuous_a: float = 0.0
    interrupting_ka: float = 0.0
    fast_operations: int = 2
    delayed_operations: int = 2
    reclose_intervals_s: tuple[float, ...] = field(default_factory=tuple)
    control: str = "electronic"

    @property
    def total_operations(self) -> int:
        return self.fast_operations + self.delayed_operations

    @property
    def first_reclose_s(self) -> float:
        """The dead time that decides whether islanding can be detected."""
        return self.reclose_intervals_s[0] if self.reclose_intervals_s else 0.0


@dataclass(frozen=True)
class FuseSKU(SKU):
    """A fuse link, carrying the two curve fits rather than one.

    See :class:`plant.sku.protection.FuseCurve` for why two: the minimum-melt
    curve is what an upstream device must stay above and the total-clear
    curve is what a downstream device must stay below, and a fuse
    represented by one curve coordinates on paper and blows in the field.
    """

    voltage_class_kv: float = 0.0
    rated_a: float = 0.0
    link_type: str = "K"
    interrupting_ka: float = 0.0
    min_melt_coefficient: float = 0.0
    min_melt_exponent: float = 0.0
    total_clear_coefficient: float = 0.0
    total_clear_exponent: float = 0.0
    speed_ratio: float = 7.0

    def curve(self):
        """Build the two-curve model this record describes."""
        from plant.sku.protection import FuseCurve  # noqa: PLC0415

        return FuseCurve(
            rated_a=self.rated_a,
            min_melt_coefficient=self.min_melt_coefficient,
            min_melt_exponent=self.min_melt_exponent,
            total_clear_coefficient=self.total_clear_coefficient,
            total_clear_exponent=self.total_clear_exponent,
            speed_ratio=self.speed_ratio,
            label=self.key,
        )


@dataclass(frozen=True)
class RelaySKU(SKU):
    """A protective relay, by the elements it has and the curves it can make.

    Parameters
    ----------
    elements:
        ANSI device numbers the relay implements: ``50`` instantaneous
        overcurrent, ``51`` time overcurrent, ``27``/``59`` under/over
        voltage, ``81`` frequency, ``25`` synchronism check, ``32``
        directional power, ``67`` directional overcurrent, ``21`` distance,
        ``87`` differential. **This list is what decides whether a plant can
        satisfy an interconnection requirement at all** — a utility asking
        for directional overcurrent cannot be answered with a relay that has
        no ``67``, however good its curves are.
    curve_standards:
        Which standards' curve libraries the firmware carries. A relay with
        only IEC curves cannot be set to an IEEE characteristic, and a
        coordination study that assumed otherwise has to be redone.
    communications:
        Protocols, which decide whether direct transfer trip can be
        implemented over the relay or needs a separate scheme.
    """

    elements: tuple[int, ...] = field(default_factory=tuple)
    curve_standards: tuple[str, ...] = field(default_factory=tuple)
    communications: tuple[str, ...] = field(default_factory=tuple)
    inputs: int = 0
    outputs: int = 0

    def has(self, *device_numbers: int) -> bool:
        """Whether the relay implements every element asked for."""
        return set(device_numbers) <= set(self.elements)

    def missing(self, *device_numbers: int) -> tuple[int, ...]:
        """Which requested elements it does not have.

        Returned rather than just a boolean, because the interconnection
        answer is "this relay cannot do 67 or 32", not "no".
        """
        return tuple(sorted(set(device_numbers) - set(self.elements)))


@dataclass(frozen=True)
class InstrumentTransformerSKU(SKU):
    """A current or voltage transformer, for metering and for protection.

    The two duties are different and a part suited to one is usually wrong
    for the other: a metering CT is accurate at load current and saturates
    in a fault, and a protection CT is the reverse. ``accuracy_class``
    carries which, and ``saturation_factor`` is what decides whether a
    protection CT will reproduce the fault the relay is supposed to see.

    Revenue metering accuracy is also a settlement question rather than an
    engineering one: a 0.15-class meter and a 0.3-class meter differ by an
    amount that is immaterial to protection and material to a decade of
    energy settlement.
    """

    kind: str = "current"
    ratio: str = ""
    accuracy_class: str = ""
    burden_va: float = 0.0
    saturation_factor: float = 20.0
    voltage_class_kv: float = 0.0
    revenue_grade: bool = False


# ==========================================================================
# Trackers, machinery, stacks
# ==========================================================================


@dataclass(frozen=True)
class TrackerSKU(SKU):
    """A single-axis tracker, by the geometry and the limits that bind it.

    Parameters
    ----------
    rotation_limit_deg:
        Maximum rotation from horizontal. ±60° is standard; ±45° is a
        shorter, cheaper row and gives up morning and evening energy.
    gcr_range:
        Ground coverage ratios the product supports. The lower bound is set
        by the structure and the upper by self-shading at the rotation
        limit, and the choice inside it is the single largest layout
        decision on a tracker plant.
    backtracking:
        Whether the controller backtracks. Without it a dense array shades
        itself for the first and last hour of every day, and the loss is
        far larger than any collection loss.
    stow_wind_ms, stow_angle_deg:
        The threshold at which the controller goes to stow, and where it
        goes. Both are what :func:`plant.hazard.performance.stow_derate`
        needs, and the threshold is the one a hazard study turns on.
    slope_tolerance_deg:
        Maximum north-south grade the product tolerates without grading
        work. The parameter that silently decides earthwork cost on rolling
        terrain, and the reason a cheaper tracker can be the more expensive
        plant.
    bearing_type, motor_per_row:
        Maintenance and failure-mode detail; a tracker with one motor per
        row has a different availability profile from one with a shared
        drive line.
    """

    rotation_limit_deg: float = 60.0
    gcr_range: tuple[float, float] = (0.28, 0.50)
    backtracking: bool = True
    stow_wind_ms: float = 20.0
    stow_angle_deg: float = 0.0
    slope_tolerance_deg: float = 8.5
    modules_per_row: int = 0
    bearing_type: str = "spherical"
    motor_per_row: bool = True
    independent_row_control: bool = False

    def supports_gcr(self, gcr: float) -> bool:
        return self.gcr_range[0] <= gcr <= self.gcr_range[1]


@dataclass(frozen=True)
class RotatingMachineSKU(SKU):
    """A turbine, pump, compressor or expander, by its efficiency curve.

    One record type for all of them because the questions are the same: what
    it is rated at, how efficient it is at its best point, where that point
    is, and how fast it falls away. The ``machine`` field says which it is,
    and the hydraulic ones carry a head range the electrical ones do not.

    Parameters
    ----------
    best_efficiency, best_load_fraction, curvature:
        The three numbers that make an efficiency curve. A Francis turbine
        peaks near 0.85 of rated flow and falls away sharply below 0.4; a
        pump in fixed-speed pumping mode is effectively a point. Those shapes
        are what produce the part-load penalty that dominates pumped hydro's
        round trip, and carrying them as data rather than as constants in the
        technology class is what lets a real machine's curve be substituted.
    min_load_fraction:
        Minimum stable output. Not a soft limit: below it a hydraulic
        machine cavitates and a steam turbine cannot hold vacuum.
    inertia_constant_s:
        Stored rotational energy over rating, in seconds. The number a
        weak-grid or frequency-response study needs, and the reason a
        synchronous machine and an inverter of the same rating are different
        resources.
    sub_transient_reactance_pu:
        ``X"d``. What sets the machine's fault contribution — 5 to 7 times
        rated current for a typical value of 0.15 to 0.20, against the 1.1
        to 1.5 an inverter contributes. **This single parameter is why a
        pumped-hydro scheme and a PV plant of the same rating are not the
        same interconnection problem.**
    """

    machine: str = "turbine"
    rated_power_w: float = 0.0
    best_efficiency: float = 0.0
    best_load_fraction: float = 0.85
    curvature: float = 0.35
    min_load_fraction: float = 0.3
    head_min_m: float = 0.0
    head_max_m: float = 0.0
    speed_rpm: float = 0.0
    inertia_constant_s: float = 0.0
    sub_transient_reactance_pu: float = 0.0
    start_time_s: float = 0.0

    def efficiency_at(self, load_fraction: float) -> float:
        """Efficiency at a load fraction, from the three-parameter curve."""
        return max(
            self.best_efficiency
            * (1.0 - self.curvature * (load_fraction - self.best_load_fraction) ** 2),
            0.0,
        )

    @property
    def fault_contribution_pu(self) -> float:
        """Fault current as a multiple of rated, from ``X"d``.

        The reciprocal of sub-transient reactance, which is the first-order
        answer and the one a screening study uses. Zero when the reactance
        is not recorded, rather than infinite — an unrecorded value is a gap
        in the data and should read as one.
        """
        if self.sub_transient_reactance_pu <= 0:
            return 0.0
        return 1.0 / self.sub_transient_reactance_pu


@dataclass(frozen=True)
class ElectrochemicalStackSKU(SKU):
    """An electrolyzer or fuel cell stack, by its polarization behaviour.

    Parameters
    ----------
    technology:
        ``"PEM"``, ``"alkaline"``, ``"SOEC"``, ``"SOFC"``, ``"PAFC"``,
        ``"MCFC"``. Not interchangeable: a PEM electrolyzer follows a ramp
        in seconds and an alkaline one does not, which decides whether the
        thing can chase a renewable profile at all.
    specific_energy_kwh_per_kg:
        For an electrolyzer, electricity per kilogram of hydrogen. 50-55 is
        current PEM at the stack; 39.4 is the higher heating value and is
        therefore the thermodynamic floor, so a quoted figure below it is a
        measurement error or a different basis.
    degradation_uv_per_h:
        Voltage degradation per hour of operation, which is how stack life
        is actually specified. It converts to an efficiency loss over time
        and is the reason a 20-year financial model on an 80,000-hour stack
        needs a replacement line.
    min_load_fraction, ramp_fraction_per_s:
        Turndown and ramp. A PEM stack ramps at over 10%/s and an SOEC does
        not, and for a plant following a wind profile that difference is
        the design.
    """

    technology: str = "PEM"
    rated_power_w: float = 0.0
    specific_energy_kwh_per_kg: float = 0.0
    stack_efficiency_hhv: float = 0.0
    degradation_uv_per_h: float = 0.0
    stack_life_hours: float = 0.0
    min_load_fraction: float = 0.1
    ramp_fraction_per_s: float = 0.1
    operating_pressure_bar: float = 30.0
    operating_temperature_c: float = 60.0
    water_l_per_kg: float = 9.0


# ==========================================================================
# Technologies beyond photovoltaics
# ==========================================================================


@dataclass(frozen=True)
class WindTurbineSKU(SKU):
    """A wind turbine, by the power curve that is the whole of its behaviour.

    A turbine is its curve. Rated power says what it can do at one wind
    speed; the curve says what it does at every wind speed, and since a site's
    energy is the integral of the curve against the wind distribution, two
    turbines of the same rating with different curves are different machines.

    Parameters
    ----------
    wind_speeds_ms, power_kw:
        The curve, as matched arrays. SAM's library publishes it on a 1 m/s
        grid from 0 to 30 and this carries it verbatim rather than fitting a
        parameterisation, because the cut-out behaviour — power dropping to
        zero above about 25 m/s — is a step that no smooth fit reproduces.
    iec_class:
        IEC 61400-1 wind class, which says what turbulence and extreme wind
        the structure was designed for. Class I is a high-wind site and
        Class III a low-wind one with a larger rotor for the same generator,
        and putting a Class III machine on a Class I site is a structural
        question rather than an energy one.
    specific_power_w_per_m2:
        Rated power over swept area. The number that actually classifies a
        modern turbine: below about 250 W/m² is a low-specific-power machine
        built to raise capacity factor at a low-wind site, and above 400 is
        an older high-wind design.
    """

    rated_kw: float = 0.0
    rotor_diameter_m: float = 0.0
    iec_class: str = ""
    wind_speeds_ms: tuple[float, ...] = field(default_factory=tuple)
    power_kw: tuple[float, ...] = field(default_factory=tuple)
    hub_height_m: float = 0.0

    def __post_init__(self) -> None:
        if len(self.wind_speeds_ms) != len(self.power_kw):
            raise ValueError(
                f"{self.key}: the power curve has {len(self.wind_speeds_ms)} wind "
                f"speeds and {len(self.power_kw)} powers. A curve with mismatched "
                "axes silently interpolates against the wrong speeds."
            )

    @property
    def swept_area_m2(self) -> float:
        import math  # noqa: PLC0415

        return math.pi * (self.rotor_diameter_m / 2.0) ** 2

    @property
    def specific_power_w_per_m2(self) -> float:
        area = self.swept_area_m2
        return (self.rated_kw * 1000.0 / area) if area > 0 else 0.0

    @property
    def cut_in_ms(self) -> float:
        """Where sustained generation starts: the beginning of the run of
        non-zero powers that reaches rated without returning to zero.

        Not simply the first non-zero power, which was this property's first
        definition and was wrong for one machine in SAM's library. The Evance
        R-9000 publishes 9 W at 0.59 m/s and 5 W at 1.0 m/s, then zero at
        1.53, 2.03 and 2.5, then a real start at 3.0 - so the naive reading
        gave a 5.5 m rotor a cut-in of 0.59 m/s, which is not a wind speed any
        turbine starts at. Those two points are measurement noise around zero.

        Note what this deliberately does **not** do: threshold on a fraction
        of rated power. Enercon publishes 2 kW at 2 m/s for the 2.3 MW E70,
        which is 0.09% of rated and is a genuine specification the company
        advertises. A 1%-of-rated threshold would have overridden the
        manufacturer's own figure on 43 of the 287 turbines. Returning to
        zero is the signature of noise; being small is not.
        """
        powers = self.power_kw
        if not powers:
            return 0.0
        last_zero = -1
        for index in range(powers.index(max(powers)), -1, -1):
            if powers[index] <= 0.0:
                last_zero = index
                break
        if last_zero + 1 < len(self.wind_speeds_ms):
            return self.wind_speeds_ms[last_zero + 1]
        return 0.0

    @property
    def cut_out_ms(self) -> float:
        """Speed above which the turbine shuts down.

        Read off the curve rather than carried separately, so the two cannot
        disagree. Returns the highest speed in the curve when the turbine
        never cuts out within it.
        """
        last = 0.0
        for speed, power in zip(self.wind_speeds_ms, self.power_kw, strict=True):
            if power > 0.0:
                last = speed
        return last

    def power_at(self, wind_speed_ms):
        """Interpolate the curve. Zero outside the cut-in and cut-out band.

        Linear interpolation between the published points, which is what SAM
        does and is right for a curve published on a 1 m/s grid: a spline
        would overshoot around the knee at rated power, inventing output the
        machine does not make.
        """
        import numpy as np  # noqa: PLC0415

        speeds = np.asarray(self.wind_speeds_ms, dtype=float)
        powers = np.asarray(self.power_kw, dtype=float)
        query = np.asarray(wind_speed_ms, dtype=float)
        out = np.interp(query, speeds, powers, left=0.0, right=0.0)
        return np.where(query > self.cut_out_ms, 0.0, out)


@dataclass(frozen=True)
class SolarCollectorSKU(SKU):
    """A solar thermal collector, by its certified efficiency line.

    The SRCC certification publishes a collector as two numbers: the optical
    efficiency at zero temperature difference and the slope of its loss with
    temperature difference. That is the Hottel-Whillier-Bliss form, and it is
    enough to say what the collector does at any operating temperature.

    Parameters
    ----------
    fr_ta:
        ``F_R (tau alpha)`` — the intercept. What fraction of the incident
        irradiance reaches the fluid when the fluid is at ambient.
    fr_ul:
        ``F_R U_L`` in W/m²·K — the slope. How fast the efficiency falls as
        the fluid gets hotter than ambient. A low slope is what lets an
        evacuated tube work at 150 °C where a flat plate cannot.
    iam:
        Incidence angle modifier coefficient, in the ASHRAE ``b0`` form.
    """

    srcc_number: str = ""
    collector_type: str = ""
    test_fluid: str = ""
    test_flow_kg_per_s: float = 0.0
    area_m2: float = 0.0
    fr_ta: float = 0.0
    fr_ul: float = 0.0
    iam: float = 0.0

    def efficiency_at(self, delta_t_k: float, irradiance_w_m2: float = 1000.0) -> float:
        """Collector efficiency at an operating temperature difference.

        ``eta = F_R(tau alpha) - F_R U_L * dT / G``. Clipped at zero: above
        the stagnation point the collector loses more than it gains and
        produces nothing, rather than negative heat.
        """
        if irradiance_w_m2 <= 0:
            return 0.0
        return max(self.fr_ta - self.fr_ul * delta_t_k / irradiance_w_m2, 0.0)

    def stagnation_delta_t_k(self, irradiance_w_m2: float = 1000.0) -> float:
        """Temperature difference at which output falls to zero.

        The number that decides what a collector is for. At 1,000 W/m² a
        glazed flat plate stagnates 150-200 K above ambient, an evacuated
        tube 250-350 K, and a concentrating evacuated tube higher still —
        which is the whole reason to pay for one.

        (An earlier version of this docstring said 60-80 K, which is the
        *operating* temperature difference a flat plate is used at, not its
        stagnation point. Ingesting the SRCC library and reading the numbers
        off it is what caught the error.)
        """
        return (
            self.fr_ta * irradiance_w_m2 / self.fr_ul if self.fr_ul > 0 else float("inf")
        )


@dataclass(frozen=True)
class TroughCollectorSKU(SKU):
    """A parabolic trough collector assembly, by its optics.

    The mirror, its geometry and every optical loss between the sun and the
    receiver. The losses multiply, and the product is what SAM calls the
    optical efficiency — typically 0.75 for a well-kept field, which is the
    ceiling on everything a trough plant does.

    Parameters
    ----------
    iam_f0, iam_f1, iam_f2, iam_f3:
        Incidence angle modifier as a polynomial in the incidence angle.
        Troughs track on one axis, so they run at a substantial incidence
        angle for most of the year, and this is a larger term for a trough
        than for a flat-plate array.
    tracking_error, geometry_effects, mirror_reflectance, dirt_on_mirror,
    general_optical_error:
        The loss chain, each a multiplier at or below one. Kept separate
        rather than multiplied because they are bought differently: mirror
        reflectance comes with the glass, dirt comes with the washing
        schedule, and tracking error comes with the drive.
    """

    description: str = ""
    aperture_area_m2: float = 0.0
    aperture_width_m: float = 0.0
    assembly_length_m: float = 0.0
    modules_per_assembly: int = 0
    focal_length_m: float = 0.0
    iam_f0: float = 1.0
    iam_f1: float = 0.0
    iam_f2: float = 0.0
    iam_f3: float = 0.0
    tracking_error: float = 1.0
    geometry_effects: float = 1.0
    mirror_reflectance: float = 1.0
    dirt_on_mirror: float = 1.0
    general_optical_error: float = 1.0

    @property
    def optical_efficiency(self) -> float:
        """The product of the loss chain at normal incidence."""
        return (
            self.tracking_error
            * self.geometry_effects
            * self.mirror_reflectance
            * self.dirt_on_mirror
            * self.general_optical_error
        )

    def incidence_angle_modifier(self, aoi_deg: float) -> float:
        """The IAM polynomial, evaluated at an incidence angle.

        Zero at and beyond 90 degrees, for the same reason as the
        flat-plate modifier in :mod:`plant.convert.iam`: the mirror is
        edge-on and collects nothing.
        """
        import math  # noqa: PLC0415

        if aoi_deg >= 90.0:
            return 0.0
        theta = math.radians(aoi_deg)
        cos_theta = max(math.cos(theta), 1e-9)
        value = (
            self.iam_f0
            + self.iam_f1 * theta / cos_theta
            + self.iam_f2 * theta**2 / cos_theta
            + self.iam_f3 * theta**3 / cos_theta
        )
        return max(min(value, 1.0), 0.0)


@dataclass(frozen=True)
class TroughReceiverSKU(SKU):
    """A trough receiver tube, by its absorptance, emittance and vacuum.

    The receiver is where a trough plant's thermal loss lives, and the
    parameters that set it are a coating property and a vacuum.
    ``emittance_at_400c`` is the one that matters most: a selective coating
    absorbs the solar spectrum and refuses to radiate in the infrared, and
    when the vacuum is lost the annulus convects and the loss roughly
    triples.

    ``glazing_intact`` and ``annulus_gas`` are carried because a real field
    has a few per cent of tubes in each failed state at any time, and a model
    that assumes every tube is perfect overstates a plant's output by more
    than most of the terms it is careful about.
    """

    description: str = ""
    absorber_inner_d_m: float = 0.0
    absorber_outer_d_m: float = 0.0
    envelope_inner_d_m: float = 0.0
    envelope_outer_d_m: float = 0.0
    absorber_absorptance: float = 0.0
    envelope_transmittance: float = 0.0
    envelope_absorptance: float = 0.0
    emittance_at_400c: float = 0.0
    annulus_gas: str = ""
    annulus_pressure_torr: float = 0.0
    glazing_intact: bool = True
    design_heat_loss_w_per_m: float = 0.0
    dirt_on_receiver: float = 1.0

"""Who pays, how, and why the same plant is worth different money in each.

The plan asked for "the different appropriate economic models based on the
ISO / power market / Regulator / generation stack". This is that. The claim it
rests on: **the same megawatt-hours are worth materially different money
depending on the market structure they are sold into, and the difference is
larger than most of the physical modelling in this package.**

Four structures, and they are genuinely different animals:

**Energy-only** (ERCOT). No capacity payment at all. Resource adequacy is
supposed to come from scarcity pricing — an operating reserve demand curve
that lifts energy prices as reserves tighten, with a system-wide offer cap.
A plant here earns from energy and ancillary services and nothing else, which
makes its revenue far more volatile and far more dependent on a handful of
hours. In 2021 a single week produced a significant share of the year's
revenue for some resources.

**Centralized capacity market** (PJM, ISO-NE, NYISO, MISO). A forward auction
pays for *accredited* capacity, which is not nameplate. The accreditation is
where the money is, and see below.

**Bilateral resource adequacy** (CAISO, and much of the West). An obligation
on load-serving entities rather than a centralized auction, met by contract.
Prices are reported after the fact rather than cleared, so they are a survey
rather than a market price.

**Vertically integrated / avoided cost** (much of the Southeast, parts of the
West and Mountain states). No market to sell into. A merchant plant's revenue
is what the utility's avoided cost says it is, set by a regulator, and
historically close to the utility's marginal fuel cost — which for a
gas-heavy utility means solar is valued at gas prices and nothing else.

Capacity accreditation is where the money actually is
-----------------------------------------------------
A capacity market does not pay for nameplate megawatts. It pays for an
**effective load carrying capability** — how much firm load the resource
actually lets the system serve — and for energy-limited and
weather-dependent resources that number has been **falling fast** as
penetration rises.

This is not a detail. A four-hour battery accredited at 95% and the same
battery accredited at 65% differ by a third of the capacity revenue, and
several ISOs have moved that far in under five years. A solar plant's ELCC in
a high-penetration zone can be under 20%. Any model that multiplies nameplate
by a capacity price is overstating capacity revenue by a factor of two to
five, and it is the single largest error available in renewable revenue
modelling.

The saturation is structural rather than regulatory: the first solar plant on
a summer-peaking system shifts the peak later and gets a good credit; the
hundredth has already shifted it past sunset and gets a poor one. The same is
true of storage against the duration of the net peak — a four-hour battery on
a system whose net peak is five hours long cannot cover it.

Interconnection cost allocation is also structural
---------------------------------------------------
Who pays for network upgrades differs by structure and it is not a detail
either. Under FERC's participant-funding model a generator pays for upgrades
and may receive transmission credits back; in a vertically integrated utility
the upgrade may be rate-based and recovered from load. The difference on a
$20M upgrade is the whole project.

Confidence, reused deliberately
-------------------------------
Market parameters carry :class:`~plant.sku.records.Confidence` — the same enum
the cost bands use — because they are the same kind of data: published,
ranged, and stale within a year. A capacity clearing price is a historical
fact about one auction and a forecast about any other, and the enum is what
keeps those apart.

References
----------
FERC Order No. 2003 and Order No. 845 (interconnection); Order No. 2023
(interconnection queue reform, 2023).

PJM Interconnection. *Reliability Pricing Model* Base Residual Auction
results. ISO New England, *Forward Capacity Market* auction results. NYISO
*Installed Capacity* market. MISO *Planning Resource Auction* results.

ERCOT. *Operating Reserve Demand Curve* methodology and the system-wide offer
cap as revised by Texas SB3 (2021).

Astrape Consulting and the ISOs' own ELCC studies, which are the source for
the accreditation ranges and are revised annually.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from plant.sku.records import Confidence

__all__ = [
    "MarketStructure",
    "Product",
    "CapacityMarket",
    "CAPACITY_MARKETS",
    "AccreditationCurve",
    "ACCREDITATION",
    "RevenueStack",
    "revenue_stack",
    "UpgradeAllocation",
    "allocate_upgrade",
    "ENERGY_ONLY_CAPS",
]


class MarketStructure(StrEnum):
    """How resource adequacy is procured, which decides what a plant can sell."""

    ENERGY_ONLY = "energy only"
    CENTRAL_CAPACITY = "central capacity auction"
    BILATERAL_RA = "bilateral resource adequacy"
    VERTICALLY_INTEGRATED = "vertically integrated / avoided cost"


class Product(StrEnum):
    """Revenue products, kept separate because they stack differently.

    Regulation and spinning reserve are listed apart because a resource
    cannot generally provide both from the same megawatt in the same
    interval, and a model that sums every ancillary market the resource
    *qualifies* for is double-counting the same capability.
    """

    ENERGY = "energy"
    CAPACITY = "capacity"
    REGULATION = "regulation"
    SPINNING = "spinning reserve"
    NON_SPINNING = "non-spinning reserve"
    FREQUENCY_RESPONSE = "primary frequency response"
    REC = "renewable energy certificate"


@dataclass(frozen=True)
class CapacityMarket:
    """A capacity market's price range and what it is per.

    Parameters
    ----------
    price_low, price_mid, price_high:
        In the market's own units, which differ — PJM and MISO clear in
        $/MW-day, ISO-NE and NYISO in $/kW-month. Converting silently would
        be a factor-of-thirty error available at any time, so the units stay
        on the record and :meth:`usd_per_kw_year` does the conversion
        explicitly.
    """

    iso: str
    structure: MarketStructure
    price_low: float
    price_mid: float
    price_high: float
    units: str
    confidence: Confidence
    note: str = ""

    def usd_per_kw_year(self, position: float = 0.5) -> float:
        """Annualized, in the one unit everything else here uses."""
        if not 0.0 <= position <= 1.0:
            raise ValueError("position must be in [0, 1]")
        if position <= 0.5:
            price = self.price_low + (self.price_mid - self.price_low) * (
                position / 0.5
            )
        else:
            price = self.price_mid + (self.price_high - self.price_mid) * (
                (position - 0.5) / 0.5
            )
        if self.units == "$/MW-day":
            return price * 365.0 / 1000.0
        if self.units == "$/kW-month":
            return price * 12.0
        if self.units == "$/kW-year":
            return price
        raise ValueError(f"unhandled capacity price unit {self.units!r}")

    def describe(self) -> str:
        return (
            f"{self.iso}: {self.price_low:,.0f}-{self.price_mid:,.0f}-"
            f"{self.price_high:,.0f} {self.units} "
            f"(${self.usd_per_kw_year():.0f}/kW-yr, {self.confidence})"
        )


#: Capacity market price ranges. **Historical ranges, not forecasts**, and the
#: confidence says so: every one of these is a fact about auctions that have
#: cleared and a guess about any that have not. Capacity prices are the most
#: volatile number in a renewable revenue stack — PJM's cleared below
#: $50/MW-day and above $250/MW-day within a few years of each other — so a
#: point estimate here would be worse than useless.
CAPACITY_MARKETS: dict[str, CapacityMarket] = {
    "PJM": CapacityMarket(
        iso="PJM",
        structure=MarketStructure.CENTRAL_CAPACITY,
        price_low=35.0,
        price_mid=120.0,
        price_high=330.0,
        units="$/MW-day",
        confidence=Confidence.INDICATIVE,
        note=(
            "The widest range of any US capacity market. Recent auctions moved "
            "by more than a factor of five between consecutive years, which is "
            "a statement about the auction design as much as about scarcity."
        ),
    ),
    "ISO-NE": CapacityMarket(
        iso="ISO-NE",
        structure=MarketStructure.CENTRAL_CAPACITY,
        price_low=2.0,
        price_mid=4.0,
        price_high=7.5,
        units="$/kW-month",
        confidence=Confidence.INDICATIVE,
        note="Declining trend as the market approached its demand curve foot.",
    ),
    "NYISO": CapacityMarket(
        iso="NYISO",
        structure=MarketStructure.CENTRAL_CAPACITY,
        price_low=3.0,
        price_mid=8.0,
        price_high=18.0,
        units="$/kW-month",
        confidence=Confidence.INDICATIVE,
        note=(
            "Strongly locational: New York City and Long Island clear far "
            "above upstate, and a plant's zone matters more than its "
            "technology."
        ),
    ),
    "MISO": CapacityMarket(
        iso="MISO",
        structure=MarketStructure.CENTRAL_CAPACITY,
        price_low=1.0,
        price_mid=30.0,
        price_high=240.0,
        units="$/MW-day",
        confidence=Confidence.INDICATIVE,
        note=(
            "Historically near zero and then at the cost of new entry in a "
            "single auction, because a zonal market with an import constraint "
            "either has enough capacity or does not. Seasonal since 2022, "
            "which splits the price four ways."
        ),
    ),
    "ERCOT": CapacityMarket(
        iso="ERCOT",
        structure=MarketStructure.ENERGY_ONLY,
        price_low=0.0,
        price_mid=0.0,
        price_high=0.0,
        units="$/kW-year",
        confidence=Confidence.BENCHMARK,
        note=(
            "Zero, and that is the design rather than an omission. Resource "
            "adequacy is priced into energy through the operating reserve "
            "demand curve, which means a plant's entire adequacy value "
            "arrives in a few hundred hours a year and is invisible in an "
            "average price."
        ),
    ),
    "CAISO": CapacityMarket(
        iso="CAISO",
        structure=MarketStructure.BILATERAL_RA,
        price_low=2.0,
        price_mid=5.5,
        price_high=12.0,
        units="$/kW-month",
        confidence=Confidence.INDICATIVE,
        note=(
            "Bilateral rather than cleared, so these are survey values "
            "reported after the fact. Rose sharply as the state's adequacy "
            "margin tightened."
        ),
    ),
}

#: System-wide offer caps in energy-only markets, $/MWh. The cap is the
#: ceiling on scarcity revenue and therefore on the whole adequacy signal,
#: which is why lowering it is a resource adequacy decision rather than a
#: consumer protection one.
ENERGY_ONLY_CAPS: dict[str, float] = {
    "ERCOT": 5000.0,  # reduced from 9,000 by Texas SB3 after February 2021
}


@dataclass(frozen=True)
class AccreditationCurve:
    """How a resource's capacity credit falls as its penetration rises.

    Parameters
    ----------
    at_low_penetration, at_high_penetration:
        Effective load carrying capability as a fraction of nameplate, at the
        low and high ends of the penetration range the published studies
        cover.
    saturation_pu:
        Penetration, as a fraction of system peak load, at which the credit
        has fallen roughly to its high-penetration value. This is the shape
        parameter and it is the least certain number here.

    Notes
    -----
    The decline is structural, not regulatory. The first solar plant on a
    summer-peaking system shifts the net peak later and earns a good credit;
    the hundredth has already pushed it past sunset and earns a poor one. The
    same holds for storage against the *duration* of the net peak: a
    four-hour battery on a system whose net peak is five hours long cannot
    cover it, however much energy it has.
    """

    technology: str
    at_low_penetration: float
    at_high_penetration: float
    saturation_pu: float
    confidence: Confidence
    note: str = ""

    def credit(self, penetration_pu: float) -> float:
        """Capacity credit at a given penetration, as a fraction of nameplate.

        Exponential decay towards the high-penetration asymptote. The true
        shape is an ISO's loss-of-load study and is not exponential; this is
        a two-point interpolation that reproduces the published endpoints and
        the direction, and it says so rather than implying a model.
        """
        if penetration_pu < 0.0:
            raise ValueError("penetration cannot be negative")
        if self.saturation_pu <= 0.0:
            return self.at_high_penetration
        decay = np.exp(-3.0 * penetration_pu / self.saturation_pu)
        return float(
            self.at_high_penetration
            + (self.at_low_penetration - self.at_high_penetration) * decay
        )

    def describe(self) -> str:
        return (
            f"{self.technology}: {100 * self.at_low_penetration:.0f}% at low "
            f"penetration falling to {100 * self.at_high_penetration:.0f}% by "
            f"{100 * self.saturation_pu:.0f}% of peak load ({self.confidence})"
        )


#: Capacity accreditation by technology. Every entry is ``INDICATIVE``:
#: these come from ISO loss-of-load studies that are revised annually and
#: that disagree with each other, and the direction of travel has been
#: consistently downward for every weather-dependent and energy-limited
#: resource.
ACCREDITATION: dict[str, AccreditationCurve] = {
    "solar_fixed": AccreditationCurve(
        technology="Fixed-tilt solar",
        at_low_penetration=0.55,
        at_high_penetration=0.10,
        saturation_pu=0.25,
        confidence=Confidence.INDICATIVE,
        note=(
            "The steepest decline of any resource. Fixed tilt peaks at solar "
            "noon and the net peak moves to sunset, so saturation is faster "
            "than for tracking."
        ),
    ),
    "solar_tracking": AccreditationCurve(
        technology="Single-axis tracking solar",
        at_low_penetration=0.65,
        at_high_penetration=0.15,
        saturation_pu=0.30,
        confidence=Confidence.INDICATIVE,
        note=(
            "Holds output later into the afternoon than fixed tilt, which is "
            "worth roughly five points of credit at the same penetration - "
            "one of the few cases where a plant design choice changes a "
            "capacity payment."
        ),
    ),
    "wind_land": AccreditationCurve(
        technology="Land-based wind",
        at_low_penetration=0.25,
        at_high_penetration=0.10,
        saturation_pu=0.35,
        confidence=Confidence.INDICATIVE,
        note=(
            "Starts low and falls less far, because wind is weakly rather "
            "than strongly correlated with the peak. Regionally enormous "
            "variation: a winter-peaking system values it very differently."
        ),
    ),
    "storage_4h": AccreditationCurve(
        technology="4-hour storage",
        at_low_penetration=0.95,
        at_high_penetration=0.55,
        saturation_pu=0.15,
        confidence=Confidence.INDICATIVE,
        note=(
            "The decline that has caught the most projects out. Near-full "
            "credit at low penetration, then falling as storage lengthens the "
            "net peak it is trying to cover - each battery added makes the "
            "remaining peak longer and flatter, which is exactly the shape a "
            "four-hour resource is worst at."
        ),
    ),
    "storage_8h": AccreditationCurve(
        technology="8-hour storage",
        at_low_penetration=0.98,
        at_high_penetration=0.80,
        saturation_pu=0.20,
        confidence=Confidence.INDICATIVE,
        note=(
            "Saturates much more slowly, which is the capacity-market case "
            "for duration and is usually the weaker half of the argument - "
            "the energy arbitrage case is stronger."
        ),
    ),
    "gas_cc": AccreditationCurve(
        technology="Combined cycle",
        at_low_penetration=0.95,
        at_high_penetration=0.92,
        saturation_pu=0.50,
        confidence=Confidence.BENCHMARK,
        note=(
            "Nearly flat, and the reference case. The small decline is forced "
            "outage rate and correlated winter failure, not saturation."
        ),
    ),
}


@dataclass(frozen=True)
class RevenueStack:
    """What a plant earns, by product, with the accreditation applied."""

    structure: MarketStructure
    energy_usd: float
    capacity_usd: float
    ancillary_usd: float
    rec_usd: float
    accredited_mw: float
    nameplate_mw: float
    components: dict[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def total_usd(self) -> float:
        return self.energy_usd + self.capacity_usd + self.ancillary_usd + self.rec_usd

    @property
    def accreditation(self) -> float:
        return (
            self.accredited_mw / self.nameplate_mw if self.nameplate_mw > 0 else 0.0
        )

    @property
    def capacity_share(self) -> float:
        return self.capacity_usd / self.total_usd if self.total_usd > 0 else 0.0

    def report(self) -> str:
        lines = [f"Revenue stack ({self.structure})", "=" * 40, ""]
        for label, amount in (
            ("energy", self.energy_usd),
            ("capacity", self.capacity_usd),
            ("ancillary", self.ancillary_usd),
            ("RECs", self.rec_usd),
        ):
            share = amount / self.total_usd if self.total_usd > 0 else 0.0
            lines.append(f"  {label:<12} ${amount:>14,.0f}  {100 * share:5.1f}%")
        lines.append(f"  {'total':<12} ${self.total_usd:>14,.0f}")
        lines.append("")
        lines.append(
            f"  accredited {self.accredited_mw:.1f} MW of {self.nameplate_mw:.1f} "
            f"MW nameplate ({100 * self.accreditation:.0f}%)"
        )
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def revenue_stack(
    *,
    iso: str,
    technology: str,
    nameplate_mw: float,
    annual_energy_mwh: float,
    captured_price_usd_per_mwh: float,
    penetration_pu: float = 0.0,
    ancillary_usd_per_kw_year: float = 0.0,
    rec_usd_per_mwh: float = 0.0,
    capacity_position: float = 0.5,
) -> RevenueStack:
    """Annual revenue by product, with capacity accredited rather than assumed.

    Parameters
    ----------
    captured_price_usd_per_mwh:
        The **captured** price, not the average. A solar plant in a
        solar-heavy market captures well below the annual average because its
        output is concentrated in the hours its own fleet depresses. The
        ratio is 0.7 to 0.9 in moderately-penetrated markets and has gone
        below 0.5 in heavily-penetrated ones, and using the average instead
        is a 10 to 50% revenue error. This function takes the captured price
        and does not compute it, because computing it needs an hourly price
        shape — which is what :mod:`plant.econ.dispatch` is for.
    penetration_pu:
        The technology's penetration as a fraction of system peak load, which
        is what sets the capacity credit. Defaults to zero, meaning the
        most optimistic credit the curve offers — and a note says so.

    Raises
    ------
    KeyError
        For an unknown ISO or technology, listing the known ones.
    """
    if iso not in CAPACITY_MARKETS:
        raise KeyError(
            f"no market data for {iso!r}. Known: {sorted(CAPACITY_MARKETS)}"
        )
    if technology not in ACCREDITATION:
        raise KeyError(
            f"no accreditation curve for {technology!r}. Known: "
            f"{sorted(ACCREDITATION)}"
        )

    market = CAPACITY_MARKETS[iso]
    curve = ACCREDITATION[technology]
    credit = curve.credit(penetration_pu)
    accredited_mw = nameplate_mw * credit

    energy = annual_energy_mwh * captured_price_usd_per_mwh
    capacity = accredited_mw * 1000.0 * market.usd_per_kw_year(capacity_position)
    ancillary = nameplate_mw * 1000.0 * ancillary_usd_per_kw_year
    recs = annual_energy_mwh * rec_usd_per_mwh

    notes: list[str] = []
    if market.structure is MarketStructure.ENERGY_ONLY:
        notes.append(
            f"{iso} is energy-only: there is no capacity payment, and the "
            "adequacy value is inside the energy price through scarcity "
            f"pricing up to a ${ENERGY_ONLY_CAPS.get(iso, float('nan')):,.0f}"
            "/MWh cap. An average captured price will not contain it - "
            "scarcity revenue arrives in a few hundred hours."
        )
    if market.structure is MarketStructure.BILATERAL_RA:
        notes.append(
            f"{iso} procures adequacy bilaterally, so the capacity price here "
            "is a survey of reported contracts rather than a cleared price."
        )
    if penetration_pu <= 0.0:
        notes.append(
            "Penetration was not given, so the capacity credit is the "
            "low-penetration value - the most favourable the curve offers. On "
            "any real system this is optimistic, and for a four-hour battery "
            "it is optimistic by about 40 points."
        )
    notes.append(
        f"Capacity accredited at {100 * credit:.0f}% of nameplate "
        f"({curve.confidence}). Multiplying nameplate by a capacity price "
        "instead would overstate capacity revenue by a factor of "
        f"{1 / credit:.1f}."
    )
    if ancillary_usd_per_kw_year > 0:
        notes.append(
            "Ancillary revenue is taken as given. A resource cannot generally "
            "provide regulation and reserve from the same megawatt in the same "
            "interval, so summing every market it qualifies for would "
            "double-count the capability."
        )

    return RevenueStack(
        structure=market.structure,
        energy_usd=energy,
        capacity_usd=capacity,
        ancillary_usd=ancillary,
        rec_usd=recs,
        accredited_mw=accredited_mw,
        nameplate_mw=nameplate_mw,
        components={
            "capacity_price_usd_per_kw_year": market.usd_per_kw_year(
                capacity_position
            ),
            "capacity_credit": credit,
            "captured_price_usd_per_mwh": captured_price_usd_per_mwh,
        },
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class UpgradeAllocation:
    """Who pays for a network upgrade, and what the generator nets."""

    structure: MarketStructure
    upgrade_usd: float
    generator_funds_usd: float
    credited_usd: float
    credit_years: float
    note: str

    @property
    def net_cost_usd(self) -> float:
        """What the generator actually bears, undiscounted."""
        return self.generator_funds_usd - self.credited_usd

    def present_value_usd(self, rate: float) -> float:
        """And discounted, which is the number that matters.

        Transmission credits are repaid over years without interest, so a
        dollar credited is worth well under a dollar funded. At an 8%
        discount over five years a fully-credited upgrade still costs the
        generator about a fifth of its face value.
        """
        from plant.econ.finance import present_value  # noqa: PLC0415

        if self.credit_years <= 0 or self.credited_usd <= 0:
            return self.generator_funds_usd
        annual = self.credited_usd / self.credit_years
        years = int(np.ceil(self.credit_years))
        stream = np.full(years, annual)
        return self.generator_funds_usd - present_value(stream, rate)


def allocate_upgrade(
    upgrade_usd: float,
    *,
    structure: MarketStructure,
    credit_fraction: float | None = None,
    credit_years: float = 5.0,
) -> UpgradeAllocation:
    """How a network upgrade cost lands, by market structure.

    Under FERC's participant-funding model a generator funds network upgrades
    up front and receives transmission credits back over time; in a
    vertically integrated utility the upgrade is more often rate-based and
    recovered from load, so the generator's share is smaller or zero. The
    difference on a $20M upgrade decides projects.

    The credit is **not** free money. It is repaid without interest, so its
    present value is well below its face value — :meth:`present_value_usd` is
    what says so, and the undiscounted ``net_cost_usd`` is deliberately the
    less prominent property.
    """
    defaults = {
        MarketStructure.CENTRAL_CAPACITY: 1.0,
        MarketStructure.ENERGY_ONLY: 1.0,
        MarketStructure.BILATERAL_RA: 1.0,
        MarketStructure.VERTICALLY_INTEGRATED: 0.0,
    }
    fraction = credit_fraction if credit_fraction is not None else defaults[structure]
    fraction = min(max(fraction, 0.0), 1.0)

    if structure is MarketStructure.VERTICALLY_INTEGRATED:
        note = (
            "Vertically integrated: network upgrades are more often rate-based "
            "and recovered from load than assigned to the generator. That is a "
            "regulatory determination rather than a tariff formula, and it is "
            "the single largest uncertainty in an interconnection cost "
            "estimate in these territories."
        )
        funds = upgrade_usd * (1.0 - fraction) if credit_fraction is not None else 0.0
        return UpgradeAllocation(
            structure=structure,
            upgrade_usd=upgrade_usd,
            generator_funds_usd=funds,
            credited_usd=0.0,
            credit_years=0.0,
            note=note,
        )

    return UpgradeAllocation(
        structure=structure,
        upgrade_usd=upgrade_usd,
        generator_funds_usd=upgrade_usd,
        credited_usd=upgrade_usd * fraction,
        credit_years=credit_years,
        note=(
            "Participant funding: the generator funds the upgrade and receives "
            f"transmission credits for {100 * fraction:.0f}% of it over "
            f"{credit_years:.0f} years, without interest. Use "
            "present_value_usd - the undiscounted net cost overstates what the "
            "credit is worth."
        ),
    )

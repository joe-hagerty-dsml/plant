"""Technology-level capital cost bands: the tier that actually has prices.

**There is no SKU-level price database for power plant equipment, and this
module exists because of that.** SAM ships fourteen equipment libraries
covering 24,000-odd parts and not one of them carries a dollar figure. The
CEC lists a module's temperature coefficient to four decimals and says
nothing about what it costs. That is not an oversight: a module price is a
contract term, it moves 20% in a quarter, and a public library that carried
one would be wrong more often than right.

So prices in this package live at two tiers, and the tiers are kept apart on
purpose:

**Tier 1 - part-level bands** (:mod:`plant.sku.passive`,
:mod:`plant.sku.switching`, :mod:`plant.sku.machinery`). A few dozen
representative transformers, conductors and switchgear with
:class:`~plant.sku.records.CostBand` ranges wide enough to be honest about
where they came from, generally +/-25% to +/-35%. These exist because the
interconnection bill of materials has to price *specific parts* - a 115 kV
breaker is a line item, not a percentage - and because the alternative was a
hard-coded number with no band at all.

**Tier 2 - technology-level bands** (this module). What the public record
actually supports: the NREL Annual Technology Baseline's
conservative/moderate/advanced cases, the NREL cost benchmark reports, and
Lazard's LCOE appendices, all stated as ranges across a whole plant. These
are the numbers to use for anything above the switchyard fence.

Why not just publish tier 2 and skip tier 1? Because a $/kW figure cannot
answer "does the interconnection need a ring bus or a single breaker", which
is a difference of two breakers and several million dollars on a 100 MW
plant, and which the whole :mod:`plant.interconnect` package exists to
decide. And why not extend tier 1 to cover everything? Because the data is
not there, and fabricating a 21,677-row price list would be the single most
damaging thing this package could do.

What the bands here are and are not
-----------------------------------
Every entry is **overnight capital cost, excluding interconnection**, in the
stated year's dollars. Interconnection is excluded deliberately: it is the
one cost this package models bottom-up from parts, and double-counting it
inside a $/kW benchmark is a common and expensive mistake. A plant estimate
is therefore ``estimate_capex(...) + BillOfMaterials.total_at(...)``, and
:func:`total_plant_capex` does exactly that sum so the convention is in one
place.

Confidence is honest and mostly low. A technology with a decade of
competitive procurement behind it (utility PV, land-based wind, four-hour
lithium) gets ``BENCHMARK``. A technology with a handful of built projects
gets ``INDICATIVE`` and a band wide enough to say so - iron-air runs 3:1 and
gravity storage worse, because the public figures are vendor targets rather
than delivered costs, and a +/-15% band around a target would be a fiction
dressed as an estimate.

References
----------
NREL (2024). *Annual Technology Baseline*. https://atb.nrel.gov - the
primary source for most entries. ATB cases are named
conservative/moderate/advanced, which map onto high/mid/low here.

Ramasamy, V. et al. (2023). *U.S. Solar Photovoltaic System and Energy
Storage Cost Benchmarks, With Minimum Sustainable Price Analysis: Q1 2023*.
NREL/TP-7A40-87303.

Lazard (2024). *Levelized Cost of Energy+*, version 17.0 - used where the
ATB has no entry, and noted per record where that is the case.

Mongird, K. et al. (2020). *2020 Grid Energy Storage Technology Cost and
Performance Assessment*. PNNL, DOE/PA-0204 - the source for the mechanical
and flow storage entries the ATB does not cover.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from plant.sku.records import Confidence, CostBand

__all__ = [
    "CostBasis",
    "TechnologyCost",
    "BENCHMARKS",
    "benchmark",
    "estimate_capex",
    "total_plant_capex",
    "ATB_YEAR",
]

#: Dollar year every band in this module is stated in. One year for the whole
#: table, because mixing years across a capital stack is the usual way an
#: estimate comes out low, and :meth:`CostBand.escalate` is how to move it.
ATB_YEAR = 2023


class CostBasis(StrEnum):
    """What a band is per.

    The distinction that matters most here is AC against DC for photovoltaics.
    A utility plant at a 1.3 DC/AC ratio costs 30% more per AC watt than per
    DC watt, published benchmarks use both, and getting it backwards is a
    30% error that looks entirely plausible.
    """

    PER_KW_AC = "per kW AC"
    PER_KW_DC = "per kW DC"
    PER_KWH = "per kWh"
    PER_KW_PLUS_KWH = "per kW power plus per kWh energy"


@dataclass(frozen=True)
class TechnologyCost:
    """A technology's capital and operating cost, as published ranges.

    Parameters
    ----------
    capacity_band:
        Capital cost per kW. For storage with a
        :attr:`CostBasis.PER_KW_PLUS_KWH` basis this is the power-conversion
        half only, and ``energy_band`` carries the rest.
    energy_band:
        Capital cost per kWh, for storage. The split matters: a four-hour and
        a hundred-hour battery of the same chemistry have wildly different
        $/kW and nearly identical $/kWh, and a table that published only
        $/kW would make long-duration storage look absurd.
    fixed_om_band:
        Fixed operating cost per kW per year. Variable O&M is deliberately
        absent - it is a dispatch input rather than a capital one and belongs
        with the market model.
    """

    technology: str
    basis: CostBasis
    capacity_band: CostBand
    energy_band: CostBand | None = None
    fixed_om_band: CostBand | None = None
    note: str = ""

    @property
    def confidence(self) -> Confidence:
        """The weakest confidence across this record's bands."""
        order = list(Confidence)
        bands = [self.capacity_band, self.energy_band, self.fixed_om_band]
        return max(
            (b.confidence for b in bands if b is not None),
            key=order.index,
        )

    def describe(self) -> str:
        lines = [f"{self.technology} ({self.basis}, {self.confidence})"]
        lines.append(f"  capacity: {self.capacity_band.describe()}")
        if self.energy_band is not None:
            lines.append(f"  energy:   {self.energy_band.describe()}")
        if self.fixed_om_band is not None:
            lines.append(f"  fixed O&M:{self.fixed_om_band.describe()}")
        if self.note:
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)


def _band(
    low: float,
    mid: float,
    high: float,
    *,
    basis: str,
    source: str,
    confidence: Confidence,
) -> CostBand:
    return CostBand(
        low=low,
        mid=mid,
        high=high,
        basis=basis,
        year=ATB_YEAR,
        confidence=confidence,
        source=source,
        scope="installed",
    )


_ATB = "NREL ATB 2024"
_BENCH = "NREL Q1 2023 cost benchmark (NREL/TP-7A40-87303)"
_PNNL = "PNNL 2020 storage cost assessment (DOE/PA-0204)"
_LAZARD = "Lazard LCOE+ v17.0 (2024)"


#: Technology-level capital cost bands. Keyed to match
#: :mod:`plant.tech.registry` where a technology appears in both.
#:
#: Read the confidence column before the number. Half this table is
#: ``INDICATIVE``, which means the band is wide because the public record is
#: thin, not because the technology is risky.
BENCHMARKS: dict[str, TechnologyCost] = {
    # -- photovoltaic ----------------------------------------------------
    "pv_utility_tracking": TechnologyCost(
        technology="Utility PV, single-axis tracking",
        basis=CostBasis.PER_KW_DC,
        capacity_band=_band(
            1000.0, 1200.0, 1500.0,
            basis="per kW DC",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            15.0, 19.0, 25.0,
            basis="per kW DC-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "The best-evidenced number in this table: a decade of competitive "
            "procurement at scale. Per kW DC - multiply by the DC/AC ratio "
            "before comparing against a per-kW-AC figure."
        ),
    ),
    "pv_utility_fixed": TechnologyCost(
        technology="Utility PV, fixed tilt",
        basis=CostBasis.PER_KW_DC,
        capacity_band=_band(
            900.0, 1080.0, 1350.0,
            basis="per kW DC",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            13.0, 16.0, 21.0,
            basis="per kW DC-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "Roughly 10% below tracking on capital and 10-25% below on yield, "
            "which is why tracking wins almost everywhere it is buildable."
        ),
    ),
    "pv_commercial_rooftop": TechnologyCost(
        technology="Commercial rooftop PV",
        basis=CostBasis.PER_KW_DC,
        capacity_band=_band(
            1500.0, 1850.0, 2300.0,
            basis="per kW DC",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            15.0, 19.0, 24.0,
            basis="per kW DC-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
    ),
    "pv_residential": TechnologyCost(
        technology="Residential PV",
        basis=CostBasis.PER_KW_DC,
        capacity_band=_band(
            2500.0, 3100.0, 3900.0,
            basis="per kW DC",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            24.0, 31.0, 40.0,
            basis="per kW DC-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "Two and a half times utility scale per watt, almost all of it "
            "soft cost rather than hardware."
        ),
    ),
    # -- wind ------------------------------------------------------------
    "wind_land_based": TechnologyCost(
        technology="Land-based wind",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            1200.0, 1450.0, 1800.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            28.0, 35.0, 45.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
    ),
    "wind_offshore_fixed": TechnologyCost(
        technology="Offshore wind, fixed-bottom",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            3300.0, 4300.0, 5800.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        fixed_om_band=_band(
            75.0, 100.0, 135.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Wide and rising rather than falling: several US projects were "
            "repriced upward or cancelled outright in 2023-24, so the ATB's "
            "own trajectory is the least reliable part of this entry."
        ),
    ),
    "wind_offshore_floating": TechnologyCost(
        technology="Offshore wind, floating",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            4500.0, 6500.0, 9500.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note="Almost no delivered-cost evidence at commercial scale.",
    ),
    # -- electrochemical storage ------------------------------------------
    "bess_lfp_4h": TechnologyCost(
        technology="Lithium iron phosphate BESS, 4-hour",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            180.0, 230.0, 300.0,
            basis="per kW (power conversion and balance of plant)",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        energy_band=_band(
            180.0, 230.0, 310.0,
            basis="per kWh (cells, racks, enclosure)",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        fixed_om_band=_band(
            8.0, 12.0, 18.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "Split into power and energy because that is the only split that "
            "survives a change of duration. A 4-hour system at the midpoints "
            "is $230/kW + 4 x $230/kWh = $1,150/kW."
        ),
    ),
    "bess_nmc_4h": TechnologyCost(
        technology="Lithium NMC BESS, 4-hour",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            180.0, 235.0, 310.0,
            basis="per kW",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        energy_band=_band(
            200.0, 260.0, 350.0,
            basis="per kWh",
            source=_BENCH,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "Above LFP on cost and below it on cycle life, which is why "
            "stationary storage moved to LFP almost entirely."
        ),
    ),
    "bess_vanadium_flow": TechnologyCost(
        technology="Vanadium redox flow battery",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            600.0, 900.0, 1400.0,
            basis="per kW (stack and power electronics)",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            180.0, 300.0, 500.0,
            basis="per kWh (electrolyte and tankage)",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "The opposite cost *shape* to lithium - expensive power, cheaper "
            "energy - but no longer a cheaper energy *level*, and that is the "
            "entry worth reading twice. The thesis that flow batteries win "
            "past 8-10 hours was formed against 2018 lithium prices. Lithium "
            "energy cost has since fallen below vanadium's, so on these bands "
            "flow never crosses lithium at any duration. "
            "benchmarks/duration_crossover.py demonstrates it. Treat a "
            "crossover claim sourced from before about 2021 as describing a "
            "market that no longer exists."
        ),
    ),
    "bess_sodium_ion": TechnologyCost(
        technology="Sodium-ion BESS",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            180.0, 240.0, 320.0,
            basis="per kW",
            source=_LAZARD,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            150.0, 250.0, 400.0,
            basis="per kWh",
            source=_LAZARD,
            confidence=Confidence.INDICATIVE,
        ),
        note="Early commercial. Band is vendor guidance, not delivered cost.",
    ),
    "iron_air": TechnologyCost(
        technology="Iron-air battery, 100-hour",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            800.0, 1400.0, 2400.0,
            basis="per kW",
            source="vendor target, no delivered-cost evidence",
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            15.0, 30.0, 60.0,
            basis="per kWh",
            source="vendor target, no delivered-cost evidence",
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "A 4:1 band on energy cost, which is as narrow as this can "
            "honestly be stated. The widely-quoted $20/kWh is a target for a "
            "plant that has not been built at scale, and quoting it as a "
            "price is how a hundred-hour storage case comes out looking free. "
            "Note the extreme shape: cheap energy and expensive power, taken "
            "much further than flow batteries."
        ),
    ),
    # -- mechanical and thermal storage ------------------------------------
    "pumped_hydro": TechnologyCost(
        technology="Pumped hydro storage",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            1500.0, 2100.0, 3200.0,
            basis="per kW",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            10.0, 35.0, 120.0,
            basis="per kWh",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "The band is wide because the cost is a civil-works cost and "
            "therefore a site cost. A good greenfield site and a bad one "
            "differ by more than any technology choice in this table, which "
            "is why a $/kW figure for pumped hydro is nearly meaningless "
            "without naming the site."
        ),
    ),
    "compressed_air": TechnologyCost(
        technology="Compressed air energy storage",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            850.0, 1300.0, 2000.0,
            basis="per kW",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            2.0, 15.0, 60.0,
            basis="per kWh",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Energy cost is a geology cost: a solution-mined salt cavern is "
            "at the bottom of this band and a purpose-built vessel is off "
            "the top of it. Same caveat as pumped hydro, same reason."
        ),
    ),
    "liquid_air": TechnologyCost(
        technology="Liquid air energy storage",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            1100.0, 1700.0, 2600.0,
            basis="per kW",
            source=_LAZARD,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            30.0, 60.0, 120.0,
            basis="per kWh",
            source=_LAZARD,
            confidence=Confidence.INDICATIVE,
        ),
        note="Site-independent, unlike CAES, and priced accordingly.",
    ),
    "flywheel": TechnologyCost(
        technology="Flywheel storage",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            1200.0, 1900.0, 3000.0,
            basis="per kW",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            3000.0, 5500.0, 9000.0,
            basis="per kWh",
            source=_PNNL,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Energy cost two orders of magnitude above lithium, which is not "
            "a defect: nothing buys a flywheel for energy. It is a frequency "
            "response asset and the $/kW is the number that matters."
        ),
    ),
    "gravity_storage": TechnologyCost(
        technology="Gravity storage",
        basis=CostBasis.PER_KW_PLUS_KWH,
        capacity_band=_band(
            800.0, 1600.0, 3200.0,
            basis="per kW",
            source="vendor guidance, minimal delivered-cost evidence",
            confidence=Confidence.INDICATIVE,
        ),
        energy_band=_band(
            50.0, 150.0, 450.0,
            basis="per kWh",
            source="vendor guidance, minimal delivered-cost evidence",
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "A 4:1 band on power and 9:1 on energy. The honest reading is "
            "that nobody outside the vendors knows what this costs, and the "
            "band is wide enough to say so rather than implying a precision "
            "the evidence cannot support."
        ),
    ),
    "thermal_salt": TechnologyCost(
        technology="Molten salt thermal storage",
        basis=CostBasis.PER_KWH,
        capacity_band=_band(
            18.0, 26.0, 40.0,
            basis="per kWh thermal",
            source=_ATB,
            confidence=Confidence.BENCHMARK,
        ),
        note=(
            "Per kWh *thermal*. Divide by the power block's efficiency - "
            "0.38 to 0.42 for a trough - before comparing against an "
            "electrical storage cost."
        ),
    ),
    # -- concentrating solar -----------------------------------------------
    "csp_trough_tes": TechnologyCost(
        technology="Parabolic trough CSP with thermal storage",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            5500.0, 7300.0, 10000.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        fixed_om_band=_band(
            60.0, 80.0, 110.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Very few recent US projects, so the band reflects a thin and "
            "ageing evidence base rather than disagreement about the "
            "technology."
        ),
    ),
    "csp_tower_tes": TechnologyCost(
        technology="Power tower CSP with thermal storage",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            5000.0, 7000.0, 10500.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
    ),
    # -- hydrogen -----------------------------------------------------------
    "electrolyzer_pem": TechnologyCost(
        technology="PEM electrolyzer",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            1000.0, 1600.0, 2400.0,
            basis="per kW electrical input",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Per kW of electrical *input*, not hydrogen output. Converting "
            "between the two needs the stack efficiency, and conflating them "
            "is a 30-40% error."
        ),
    ),
    "electrolyzer_alkaline": TechnologyCost(
        technology="Alkaline electrolyzer",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            700.0, 1150.0, 1800.0,
            basis="per kW electrical input",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note="Cheaper and slower-responding than PEM.",
    ),
    "fuel_cell_pem": TechnologyCost(
        technology="PEM fuel cell, stationary",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            2000.0, 3200.0, 5000.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
    ),
    "fuel_cell_sofc": TechnologyCost(
        technology="Solid oxide fuel cell",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            2500.0, 4000.0, 6500.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "Higher efficiency and higher capital than PEM, and the "
            "high-grade waste heat is what makes a cogeneration case work."
        ),
    ),
    "hydrogen_peaker": TechnologyCost(
        technology="Hydrogen-capable combustion turbine, peaking duty",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            900.0, 1250.0, 1700.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        fixed_om_band=_band(
            15.0, 22.0, 32.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note=(
            "The turbine is the cheap part. A hydrogen peaker's cost is "
            "dominated by fuel supply and storage, which this entry excludes "
            "entirely - so it is a floor, not an estimate."
        ),
    ),
    "hydrogen_combined_cycle": TechnologyCost(
        technology="Hydrogen-capable combined cycle, baseload duty",
        basis=CostBasis.PER_KW_AC,
        capacity_band=_band(
            1050.0, 1400.0, 1900.0,
            basis="per kW AC",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        fixed_om_band=_band(
            25.0, 33.0, 45.0,
            basis="per kW-year",
            source=_ATB,
            confidence=Confidence.INDICATIVE,
        ),
        note="Same fuel-supply caveat as the peaker, and it matters more here.",
    ),
}


def benchmark(technology: str) -> TechnologyCost:
    """Look up a technology, with a usable error when it is absent."""
    try:
        return BENCHMARKS[technology]
    except KeyError:
        raise KeyError(
            f"no cost benchmark for {technology!r}. Known technologies: "
            f"{sorted(BENCHMARKS)}"
        ) from None


def estimate_capex(
    technology: str,
    *,
    power_mw: float,
    energy_mwh: float | None = None,
    position: float = 0.5,
) -> float:
    """Overnight capital cost, **excluding interconnection**.

    Parameters
    ----------
    position:
        Where in each band to read, 0 low to 1 high, applied consistently to
        the power and energy halves. Moving them together is deliberate - the
        things that move storage prices move cells and inverters at once.

    Raises
    ------
    ValueError
        If a technology with an energy band is priced without a duration.
        Defaulting it would silently price a four-hour battery as a
        zero-hour one, which is a 80% error that produces a plausible number.
    """
    tech = benchmark(technology)
    total = tech.capacity_band.at(position) * power_mw * 1000.0
    if tech.energy_band is not None:
        if energy_mwh is None:
            raise ValueError(
                f"{technology} prices power and energy separately, so it needs "
                "energy_mwh. Omitting it would price the storage at zero and "
                "return a plausible-looking number."
            )
        total += tech.energy_band.at(position) * energy_mwh * 1000.0
    elif energy_mwh is not None:
        raise ValueError(
            f"{technology} has no energy band, so energy_mwh has nowhere to "
            "go and would be silently ignored."
        )
    return total


def total_plant_capex(
    technology: str,
    *,
    power_mw: float,
    interconnection_usd: float,
    energy_mwh: float | None = None,
    position: float = 0.5,
) -> dict[str, float]:
    """The sum this package exists to make: benchmark plus bottom-up.

    The technology band covers everything inside the fence and the
    interconnection figure comes from :mod:`plant.interconnect.equipment`,
    priced from actual parts. Keeping the addition in one function is what
    stops the interconnection being counted twice - once inside a $/kW
    benchmark that already included it, and once from the bill of materials.
    """
    plant = estimate_capex(
        technology, power_mw=power_mw, energy_mwh=energy_mwh, position=position
    )
    total = plant + interconnection_usd
    return {
        "plant_usd": plant,
        "interconnection_usd": interconnection_usd,
        "total_usd": total,
        "total_per_kw": total / (power_mw * 1000.0) if power_mw > 0 else float("nan"),
        "interconnection_share": interconnection_usd / total if total > 0 else 0.0,
    }

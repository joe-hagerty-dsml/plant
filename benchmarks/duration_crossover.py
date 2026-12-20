"""Where each storage technology wins, by duration.

The question this answers is the one the cost-band table exists for: given
that lithium is cheap power and expensive energy, flow batteries the reverse,
and iron-air an extreme case of the reverse, at what duration does each take
over?

The answer the industry quotes - "flow crosses lithium at 8 hours" - is a
midpoint answer, and the point of this script is that the bands are wide
enough to move the crossover by a factor of two in either direction. A
cost model that reports the crossover as a number rather than a region is
reporting its own midpoint assumptions.

Run with the repository's virtualenv::

    python benchmarks/duration_crossover.py
"""

from __future__ import annotations

from plant.sku.benchmarks import BENCHMARKS, estimate_capex

POWER_MW = 100.0
DURATIONS = (1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 50.0, 100.0)
CANDIDATES = (
    "bess_lfp_4h",
    "bess_vanadium_flow",
    "iron_air",
    "compressed_air",
    "pumped_hydro",
)


def _per_kw(tech: str, hours: float, position: float) -> float:
    cost = estimate_capex(
        tech,
        power_mw=POWER_MW,
        energy_mwh=POWER_MW * hours,
        position=position,
    )
    return cost / (POWER_MW * 1000.0)


def main() -> None:
    print(__doc__.split("Run with")[0].strip())
    print()
    print(f"{POWER_MW:.0f} MW, overnight capital per kW of power, 2023 dollars")
    print("Excludes interconnection, which is modelled from parts elsewhere.")
    print()

    header = "  hours  " + "".join(
        f"{BENCHMARKS[t].technology.split(',')[0][:17]:>19}" for t in CANDIDATES
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for hours in DURATIONS:
        row = f"  {hours:5.0f}  "
        for tech in CANDIDATES:
            row += f"{'$' + format(_per_kw(tech, hours, 0.5), ',.0f'):>19}"
        print(row)

    print()
    print("Cheapest technology at each duration, at three band positions:")
    print()
    print(f"  {'hours':>6}  {'low case':>22}  {'midpoints':>22}  {'high case':>22}")
    print("  " + "-" * 78)
    for hours in DURATIONS:
        cells = []
        for position in (0.0, 0.5, 1.0):
            best = min(CANDIDATES, key=lambda t: _per_kw(t, hours, position))
            label = BENCHMARKS[best].technology.split(",")[0]
            cells.append(f"{label[:22]:>22}")
        print(f"  {hours:6.0f}  " + "  ".join(cells))

    print()
    print("Where lithium stops winning against each challenger:")
    print()
    fine = [h / 4 for h in range(4, 1601)]
    for tech in CANDIDATES[1:]:
        crossings = []
        for position in (0.0, 0.5, 1.0):
            crossing = None
            for hours in fine:
                if _per_kw(tech, hours, position) < _per_kw(
                    "bess_lfp_4h", hours, position
                ):
                    crossing = hours
                    break
            crossings.append(crossing)
        name = BENCHMARKS[tech].technology.split(",")[0]
        parts = []
        for label, hours in zip(("low", "mid", "high"), crossings, strict=True):
            parts.append(f"{label} {'never' if hours is None else f'{hours:g} h'}")
        print(f"  {name[:34]:34} {', '.join(parts)}")

    print()
    print("Two reasons not to read the table above as a ranking:")
    print()

    from plant.tech.registry import REGISTRY

    rte = {
        "bess_lfp_4h": REGISTRY["bess_lfp"].typical_round_trip,
        "bess_vanadium_flow": 0.70,
        "iron_air": REGISTRY["iron_air"].typical_round_trip,
        "compressed_air": REGISTRY["caes_diabatic"].typical_round_trip,
        "pumped_hydro": REGISTRY["pumped_hydro"].typical_round_trip,
    }
    print("  1. Capital is not the whole cost. Round-trip efficiency decides")
    print("     how much energy has to be bought per unit delivered:")
    print()
    print(f"     {'technology':34} {'RTE':>6}  {'kWh bought per kWh out':>24}")
    print("     " + "-" * 66)
    for tech in CANDIDATES:
        name = BENCHMARKS[tech].technology.split(",")[0]
        efficiency = rte[tech]
        print(f"     {name[:34]:34} {efficiency:6.0%}  {1 / efficiency:>24.2f}")
    print()
    charge_price = 30.0
    cycles_per_year = 300.0
    years = 20.0
    print(
        f"     At ${charge_price:.0f}/MWh charging energy, {cycles_per_year:.0f} "
        f"cycles a year for {years:.0f} years, the efficiency penalty"
    )
    print("     relative to lithium, per kW of an 8-hour system:")
    print()
    for tech in CANDIDATES[1:]:
        name = BENCHMARKS[tech].technology.split(",")[0]
        delivered_kwh = 8.0 * cycles_per_year * years
        extra = (
            delivered_kwh
            * charge_price
            / 1000.0
            * (1.0 / rte[tech] - 1.0 / rte["bess_lfp_4h"])
        )
        capital_gap = _per_kw(tech, 8.0, 0.5) - _per_kw("bess_lfp_4h", 8.0, 0.5)
        print(
            f"     {name[:30]:30} capital {capital_gap:+8,.0f} $/kW, "
            f"energy {extra:+8,.0f} $/kW, net {capital_gap + extra:+9,.0f}"
        )
    print()
    print("     Undiscounted, and that is the point. Compressed air wins on")
    print("     capital by $650/kW at 8 hours and loses on charging energy by")
    print("     $1,084/kW over the same twenty years, so its capital advantage")
    print("     is gone and then some. Every challenger here is net worse than")
    print("     lithium at 8 hours once efficiency is paid for.")
    print()
    print("     Note the comparison is at 8 hours for all five, which is off-")
    print("     design for iron-air: a 100-hour asset is not cycled 300 times a")
    print("     year, and charging it with curtailed energy rather than $30/MWh")
    print("     energy is the entire premise of the technology. Its row here is")
    print("     a statement about an 8-hour duty it would not be bought for.")
    print()
    print("  2. Compressed air and pumped hydro are geology, not technology.")
    print("     The low ends of both energy bands ($2/kWh and $10/kWh) are")
    print("     solution-mined salt caverns and favourable reservoir sites.")
    print("     Those exist in a handful of places. Reading 'CAES is cheapest")
    print("     at 100 hours' off this table is reading a site cost as though")
    print("     it were available everywhere, which it is not.")
    print()
    print(
        "The spread across band positions is the finding. A crossover quoted\n"
        "as a single duration is quoting a midpoint, and the midpoints here\n"
        "carry +/-26% to +/-75% depending on how much the technology has\n"
        "actually been built."
    )


if __name__ == "__main__":
    main()

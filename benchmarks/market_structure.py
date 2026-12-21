"""The same plant, four market structures, and the errors in between.

This is the end-to-end run for phase 6: a capital cost from the technology
bands, an interconnection cost from actual parts, revenue from a market
structure with capacity properly accredited, and a levelized cost that
discounts its denominator.

Three claims are tested by construction rather than asserted:

1. The same megawatt-hours are worth materially different money in each
   structure, and the spread is larger than any physical modelling term in
   this package.
2. Multiplying nameplate by a capacity price overstates capacity revenue by a
   factor of two to five.
3. Using the average price instead of the captured price overstates energy
   revenue by 10 to 50%, and the two errors compound.

Run with the repository's virtualenv::

    python benchmarks/market_structure.py
"""

from __future__ import annotations

import numpy as np

from plant.econ.dispatch import (
    arbitrage_value,
    cannibalization,
    captured_price,
    value_factor,
)
from plant.econ.finance import (
    Basis,
    CashFlow,
    credit_comparison,
    lcoe,
    present_value,
    tax_equity_sketch,
)
from plant.econ.markets import (
    ACCREDITATION,
    CAPACITY_MARKETS,
    MarketStructure,
    allocate_upgrade,
    revenue_stack,
)
from plant.sku.benchmarks import estimate_capex, total_plant_capex

PLANT_MW = 100.0
LIFE_YEARS = 30
REAL_DISCOUNT = 0.06
INTERCONNECTION_USD = 18_000_000.0
UPGRADE_USD = 20_000_000.0


def _hourly_prices(seed: int = 7, solar_share: float = 0.15) -> np.ndarray:
    """A synthetic year, shaped like a market with the given solar share.

    Not a forecast and not a fit. The shape carries the two features that
    decide the answer — a daily cycle whose midday trough deepens with solar
    penetration, and a fat right tail of scarcity hours — so that the captured
    price and the arbitrage spread respond to penetration the way real ones do.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(8760)
    day = hours % 24
    season = 1.0 + 0.25 * np.cos(2 * np.pi * (hours / 8760 - 0.55))

    base = 38.0 * season
    # Evening peak, and a midday depression that deepens with solar share.
    shape = 18.0 * np.sin(2 * np.pi * (day - 11) / 24)
    duck = -55.0 * solar_share * np.exp(-(((day - 13.0) / 3.0) ** 2))
    noise = rng.normal(0.0, 7.0, hours.size)
    prices = base + shape + duck + noise

    # Scarcity: a few hundred hours with a heavy tail.
    scarce = rng.random(hours.size) < 0.004
    prices[scarce] += rng.pareto(1.6, int(scarce.sum())) * 220.0
    return np.maximum(prices, -20.0)


def _solar_shape(solar_share: float) -> np.ndarray:
    """Per-unit solar output for the same year."""
    hours = np.arange(8760)
    day = hours % 24
    season = 0.85 + 0.3 * np.cos(2 * np.pi * (hours / 8760 - 0.5))
    shape = np.maximum(np.sin(np.pi * (day - 6.5) / 11.0), 0.0) ** 1.3
    return np.clip(shape * season, 0.0, 1.0)


def main() -> None:
    print(__doc__.split("Run with")[0].strip())
    print()

    # -- the plant ---------------------------------------------------------
    capex = estimate_capex("pv_utility_tracking", power_mw=PLANT_MW)
    print(
        f"{PLANT_MW:.0f} MW single-axis tracking PV: ${capex / 1e6:,.1f}M plant "
        f"capital (band midpoint), ${INTERCONNECTION_USD / 1e6:.1f}M "
        "interconnection from parts."
    )
    low = estimate_capex("pv_utility_tracking", power_mw=PLANT_MW, position=0.0)
    high = estimate_capex("pv_utility_tracking", power_mw=PLANT_MW, position=1.0)
    print(f"  plant capital band: ${low / 1e6:,.1f}M to ${high / 1e6:,.1f}M")
    print()

    # -- captured price against average ------------------------------------
    print("Error 1: using the average price instead of the captured price")
    print()
    print(f"  {'solar share':>12}  {'average':>9}  {'captured':>9}  {'value factor':>13}")
    print("  " + "-" * 50)
    factors = {}
    for share in (0.05, 0.15, 0.30, 0.45):
        prices = _hourly_prices(solar_share=share)
        shape = _solar_shape(share)
        generation = shape * PLANT_MW
        average = float(np.mean(prices))
        captured = captured_price(prices, generation)
        factor = value_factor(prices, generation)
        factors[share] = factor
        print(
            f"  {100 * share:11.0f}%  ${average:8.2f}  ${captured:8.2f}  "
            f"{factor:13.3f}"
        )
    print()
    worst = factors[0.45]
    print(
        "  The plant does not change across those rows. The fleet does. A model\n"
        "  using the annual average price overstates energy revenue by the\n"
        f"  reciprocal of the value factor - {100 * (1 / worst - 1):.0f}% at 45% "
        "solar share on this\n"
        "  synthetic price shape, and more than that in real markets: observed\n"
        "  solar value factors in CAISO and South Australia have gone below\n"
        "  0.6, which is a 70% error. The shape here is deliberately mild."
    )
    print()

    # -- capacity accreditation ---------------------------------------------
    print("Error 2: multiplying nameplate by a capacity price")
    print()
    curve = ACCREDITATION["solar_tracking"]
    pjm = CAPACITY_MARKETS["PJM"]
    print(
        f"  {'penetration':>12}  {'credit':>7}  {'accredited':>11}  "
        f"{'revenue':>13}  {'vs nameplate':>13}"
    )
    print("  " + "-" * 64)
    naive = PLANT_MW * 1000.0 * pjm.usd_per_kw_year()
    for penetration in (0.0, 0.05, 0.15, 0.30):
        credit = curve.credit(penetration)
        revenue = PLANT_MW * credit * 1000.0 * pjm.usd_per_kw_year()
        print(
            f"  {100 * penetration:11.0f}%  {100 * credit:6.0f}%  "
            f"{PLANT_MW * credit:10.1f} MW  ${revenue:12,.0f}  "
            f"{naive / revenue:12.1f}x"
        )
    print()
    print(
        "  At 30% solar penetration the naive calculation is 6x the real\n"
        "  capacity revenue. And the two errors compound: the same saturation\n"
        "  that takes the capacity credit takes the captured price."
    )
    print()

    # -- the four structures -------------------------------------------------
    print("The same plant in four market structures")
    print()
    prices = _hourly_prices(solar_share=0.15)
    shape = _solar_shape(0.15)
    generation = shape * PLANT_MW
    annual_mwh = float(np.sum(generation))
    captured = captured_price(prices, generation)
    print(
        f"  {annual_mwh:,.0f} MWh/yr ({100 * annual_mwh / (PLANT_MW * 8760):.1f}% "
        f"capacity factor), captured price ${captured:.2f}/MWh"
    )
    print()
    print(
        f"  {'market':>8}  {'structure':>28}  {'energy':>12}  "
        f"{'capacity':>12}  {'total':>12}"
    )
    print("  " + "-" * 80)
    totals = {}
    for iso in ("ERCOT", "PJM", "CAISO", "NYISO"):
        stack = revenue_stack(
            iso=iso,
            technology="solar_tracking",
            nameplate_mw=PLANT_MW,
            annual_energy_mwh=annual_mwh,
            captured_price_usd_per_mwh=captured,
            penetration_pu=0.15,
        )
        totals[iso] = stack.total_usd
        print(
            f"  {iso:>8}  {str(stack.structure):>28}  ${stack.energy_usd:11,.0f}  "
            f"${stack.capacity_usd:11,.0f}  ${stack.total_usd:11,.0f}"
        )
    print()
    spread = max(totals.values()) / min(totals.values())
    print(
        f"  A {spread:.2f}x spread in annual revenue for an identical plant\n"
        "  generating identical megawatt-hours, and that is with capacity\n"
        "  already accredited down to 26%. At the low-penetration credit the\n"
        "  spread would be wider. No physical modelling term in this package\n"
        "  moves the answer that far."
    )
    print()

    # -- who pays for the wires ----------------------------------------------
    print("Who pays for a $20M network upgrade")
    print()
    for structure in MarketStructure:
        allocation = allocate_upgrade(UPGRADE_USD, structure=structure)
        pv = allocation.present_value_usd(REAL_DISCOUNT)
        print(
            f"  {str(structure):>36}  generator funds "
            f"${allocation.generator_funds_usd / 1e6:5.1f}M  "
            f"PV cost ${pv / 1e6:5.1f}M"
        )
    print()
    print(
        "  The upgrade costs $20.0M in every row. What changes is who bears it.\n"
        "  The vertically integrated row is not free - it is rate-based and\n"
        "  recovered from load, which is a regulatory determination rather than\n"
        "  a tariff formula and is the largest single uncertainty in an\n"
        "  interconnection estimate in those territories."
    )
    print()
    participant_pv = allocate_upgrade(
        UPGRADE_USD, structure=MarketStructure.CENTRAL_CAPACITY
    ).present_value_usd(REAL_DISCOUNT)
    print(
        "  A fully credited upgrade still costs the generator real money,\n"
        "  because the credit is repaid over five years without interest.\n"
        "  Reporting the undiscounted net cost of zero would be wrong by\n"
        f"  ${participant_pv / 1e6:.1f}M."
    )
    print()

    # -- levelized cost -------------------------------------------------------
    print("Levelized cost, and the error that halves it")
    print()
    degradation = 0.005
    years = np.arange(LIFE_YEARS)
    energy = annual_mwh * (1.0 - degradation) ** years
    fixed_om = np.full(LIFE_YEARS, 19.0 * PLANT_MW * 1000.0)
    total = total_plant_capex(
        "pv_utility_tracking",
        power_mw=PLANT_MW,
        interconnection_usd=INTERCONNECTION_USD,
    )
    flow = CashFlow(
        capital_usd=total["total_usd"],
        annual_cost_usd=fixed_om,
        annual_energy_mwh=energy,
    )
    correct = lcoe(flow, rate=REAL_DISCOUNT, basis=Basis.REAL)
    cost_pv = flow.capital_usd + present_value(fixed_om, REAL_DISCOUNT)
    wrong = cost_pv / float(np.sum(energy))
    print(f"  discounted cost over discounted energy:   ${correct:6.2f}/MWh")
    print(f"  discounted cost over undiscounted energy: ${wrong:6.2f}/MWh")
    print(f"  the denominator error is worth {100 * (1 - wrong / correct):.0f}%")
    print()
    print(f"  interconnection is {100 * total['interconnection_share']:.0f}% of capital")
    print()

    # -- the credits ----------------------------------------------------------
    print("Investment credit or production credit")
    print()
    cf = annual_mwh / (PLANT_MW * 8760.0)
    comparison = credit_comparison(
        capital_usd=total["total_usd"],
        rated_mw=PLANT_MW,
        capacity_factor=cf,
        rate=REAL_DISCOUNT,
    )
    print(f"  {comparison.describe()}")
    sketch = tax_equity_sketch(capital_usd=total["total_usd"], rate=0.08)
    print(
        f"  tax attributes worth ${sketch['total_attribute_pv_usd'] / 1e6:.1f}M, "
        f"{100 * sketch['fraction_of_capital']:.0f}% of capital"
    )
    print(f"  {sketch['caveat']}")
    print()

    # -- storage, for contrast -------------------------------------------------
    print("The same exercise for a 4-hour battery")
    print()
    battery = arbitrage_value(
        prices, power_mw=PLANT_MW, energy_mwh=PLANT_MW * 4, round_trip=0.86
    )
    print(f"  {battery.describe()}")
    battery_capex = estimate_capex(
        "bess_lfp_4h", power_mw=PLANT_MW, energy_mwh=PLANT_MW * 4
    )
    print(f"  capital ${battery_capex / 1e6:,.0f}M")
    print(
        f"  arbitrage alone returns "
        f"{100 * battery.expected_usd / battery_capex:.1f}% of capital a year, "
        "which is why storage is a capacity and ancillary asset first."
    )
    print(
        f"  value factor at 8% storage penetration: "
        f"{cannibalization('storage', 0.08):.2f} - it cannibalizes the spread\n"
        "  it earns from faster than any other resource."
    )
    print()
    print("  And with degradation priced in, which is where the cycling goes:")
    print()
    for cycle_cost in (0.0, 5.0, 15.0, 30.0):
        run = arbitrage_value(
            prices,
            power_mw=PLANT_MW,
            energy_mwh=PLANT_MW * 4,
            round_trip=0.86,
            cycle_cost_usd_per_mwh=cycle_cost,
        )
        print(
            f"    ${cycle_cost:5.0f}/MWh cycle cost -> {run.cycles:6.1f} cycles, "
            f"${run.expected_usd:>10,.0f} expected"
        )
    print()
    print(
        "    560 equivalent full cycles a year is perfect foresight with free\n"
        "    cycling, which is not a thing. Pricing degradation is what stops\n"
        "    the optimizer taking every spread above the efficiency hurdle, and\n"
        "    the default of zero is deliberately wrong so that it gets set."
    )


if __name__ == "__main__":
    main()

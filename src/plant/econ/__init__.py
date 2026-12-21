"""Economics: what the plant earns, what it costs, and who pays for the wires.

Phase 6 of ``docs/ROADMAP.md``. Three modules, and the split is by what kind
of error each one exists to prevent.

- :mod:`plant.econ.finance` — discounting, levelized cost, tax credits and
  depreciation. The arithmetic is trivial and the **conventions** are not: a
  levelized cost with an undiscounted denominator is 40 to 60% low, a nominal
  rate on real cash flows is 30 to 50% off, the investment credit reduces the
  depreciable basis by half, and the investment and production credits are
  mutually exclusive with a crossover that moves with the discount rate. Every
  one of those produces a plausible number, so every one is refused or
  reported rather than left to the caller.

- :mod:`plant.econ.markets` — the four market structures, and **capacity
  accreditation**, which is where the money is. A capacity market does not pay
  for nameplate; it pays for effective load carrying capability, and for
  weather-dependent and energy-limited resources that has been falling fast.
  Multiplying nameplate by a capacity price overstates capacity revenue by a
  factor of two to five and is the largest error available in renewable
  revenue modelling.

- :mod:`plant.econ.dispatch` — captured price and arbitrage. A solar plant in
  a solar-heavy market captures well below the average price, because its
  output is concentrated in the hours its own fleet depresses. Storage
  arbitrage is computed as a linear program with perfect foresight, which is
  an **upper bound** and is labelled as one everywhere it appears.

**The through-line.** Capacity accreditation and value factor are two measures
of the same saturation: a resource saturates the hours it is good at. A plant
that is losing capacity credit is losing captured price at the same time, and
a revenue model that applies one and not the other is inconsistent rather than
merely incomplete.

**What connects to the rest of the package.** The capital cost comes from
:mod:`plant.sku.benchmarks` as a band rather than a number, so every result
here inherits a range. The interconnection cost comes from
:mod:`plant.interconnect.equipment`, priced from actual parts, and
:func:`~plant.econ.markets.allocate_upgrade` decides who bears it — which
differs by market structure and, on a $20M upgrade, decides projects.
"""

from __future__ import annotations

from plant.econ.dispatch import (
    FORESIGHT_HAIRCUT,
    CannibalizationCurve,
    DispatchResult,
    arbitrage_value,
    cannibalization,
    captured_price,
    spread_hurdle,
    value_factor,
)
from plant.econ.finance import (
    FEDERAL_TAX_RATE,
    MACRS_5_YEAR,
    MACRS_7_YEAR,
    PTC_2024_USD_PER_MWH,
    Basis,
    CashFlow,
    CreditComparison,
    capital_recovery_factor,
    credit_comparison,
    depreciation_schedule,
    discount_factors,
    irr,
    lcoe,
    nominal_to_real,
    npv,
    payback_year,
    present_value,
    real_to_nominal,
    sign_changes,
    tax_equity_sketch,
)
from plant.econ.markets import (
    ACCREDITATION,
    CAPACITY_MARKETS,
    ENERGY_ONLY_CAPS,
    AccreditationCurve,
    CapacityMarket,
    MarketStructure,
    Product,
    RevenueStack,
    UpgradeAllocation,
    allocate_upgrade,
    revenue_stack,
)

__all__ = [
    "ACCREDITATION",
    "CAPACITY_MARKETS",
    "ENERGY_ONLY_CAPS",
    "FEDERAL_TAX_RATE",
    "FORESIGHT_HAIRCUT",
    "MACRS_5_YEAR",
    "MACRS_7_YEAR",
    "PTC_2024_USD_PER_MWH",
    "AccreditationCurve",
    "Basis",
    "CannibalizationCurve",
    "CapacityMarket",
    "CashFlow",
    "CreditComparison",
    "DispatchResult",
    "MarketStructure",
    "Product",
    "RevenueStack",
    "UpgradeAllocation",
    "allocate_upgrade",
    "arbitrage_value",
    "cannibalization",
    "capital_recovery_factor",
    "captured_price",
    "credit_comparison",
    "depreciation_schedule",
    "discount_factors",
    "irr",
    "lcoe",
    "nominal_to_real",
    "npv",
    "payback_year",
    "present_value",
    "real_to_nominal",
    "revenue_stack",
    "sign_changes",
    "spread_hurdle",
    "tax_equity_sketch",
    "value_factor",
]

"""Outage duration is a procurement fact, and that is the whole finding.

The chain: a fragility curve says how often an asset fails, the SKU database
says how long a replacement takes to arrive, a simulated year says how much
generation is lost while waiting, and the market layer says what that
generation was worth. Four facts that normally live in four departments.

What falls out is that **for high-voltage equipment the business interruption
is several times the replacement cost**, and that the number which decides it
is a lead time rather than a failure rate or a repair time.

Run with the repository's virtualenv::

    python benchmarks/downtime.py
"""

from __future__ import annotations

from plant.econ.markets import revenue_stack
from plant.hazard.exposure import AssetClass
from plant.risk.aggregate import (
    Exposure,
    aggregate,
    correlated_tail_penalty,
    to_rsk_portfolio,
)
from plant.risk.downtime import (
    FIELD_REPAIRABLE_FRACTION,
    Strategy,
    outage_duration,
    spare_value,
)
from plant.sku import TRANSFORMERS

PLANT_MW = 100.0
ANNUAL_MWH = 197_584.0
CAPTURED_USD_PER_MWH = 38.53
GSU_KEY = "gsu-100000-230-34.5"


def _revenue_per_hour() -> float:
    """What an hour of full outage costs, at the captured price."""
    return ANNUAL_MWH * CAPTURED_USD_PER_MWH / 8760.0


def main() -> None:
    print(__doc__.split("Run with")[0].strip())
    print()

    gsu = TRANSFORMERS[GSU_KEY]
    gsu_capital = gsu.cost.mid * gsu.kva
    per_hour = _revenue_per_hour()
    stack = revenue_stack(
        iso="PJM",
        technology="solar_tracking",
        nameplate_mw=PLANT_MW,
        annual_energy_mwh=ANNUAL_MWH,
        captured_price_usd_per_mwh=CAPTURED_USD_PER_MWH,
        penetration_pu=0.15,
    )
    print(
        f"{PLANT_MW:.0f} MW plant, {ANNUAL_MWH:,.0f} MWh/yr at "
        f"${CAPTURED_USD_PER_MWH:.2f}/MWh captured, "
        f"${stack.total_usd:,.0f} annual revenue."
    )
    print(
        f"Step-up transformer {GSU_KEY}: {gsu.kva / 1000:,.0f} MVA, "
        f"${gsu_capital:,.0f}, lead time "
        f"{gsu.cost.lead_time_weeks_low:.0f}-"
        f"{gsu.cost.lead_time_weeks_high:.0f} weeks."
    )
    print(f"An hour of full outage costs ${per_hour:,.0f} of revenue.")
    print()

    # -- the four strategies ------------------------------------------------
    print("How long the plant is down, by strategy:")
    print()
    strategies = {
        Strategy.FIELD_REPAIR: {},
        Strategy.REPLACE_FROM_SPARE: {"spare_on_site": True},
        Strategy.MOBILE_SUBSTITUTE: {"mobile_available": True},
        Strategy.REPLACE_FROM_MARKET: {},
    }
    durations = {}
    for strategy, kwargs in strategies.items():
        duration = outage_duration(
            AssetClass.TRANSFORMER,
            lead_time=gsu.cost,
            strategy=strategy,
            **kwargs,
        )
        durations[strategy] = duration
        loss = duration.hours_mid * per_hour
        print(
            f"  {str(strategy):>22}  {duration.weeks_mid:6.0f} weeks  "
            f"${loss:>12,.0f} lost revenue  "
            f"{loss / gsu_capital:5.1f}x the transformer"
        )
    print()
    print(
        "  The mobile substitute row is the trap: mobile substations exist at\n"
        "  distribution voltages and essentially not above 138 kV, which is\n"
        "  where the lead times are worst. The mitigation is available exactly\n"
        "  where the exposure is not."
    )
    print()

    # -- what the field-repairable fraction is worth -------------------------
    print("The assumption that moves it most: how much is field-repairable")
    print()
    repairable = FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER]
    print(f"  {'repairable':>11}  {'weeks down':>11}  {'lost revenue':>14}")
    print("  " + "-" * 40)
    for fraction in (0.1, 0.3, 0.5, 0.8):
        FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = fraction
        duration = outage_duration(AssetClass.TRANSFORMER, lead_time=gsu.cost)
        marker = "  <- shipped" if abs(fraction - repairable) < 1e-9 else ""
        print(
            f"  {100 * fraction:10.0f}%  {duration.weeks_mid:8.0f} wk  "
            f"${duration.hours_mid * per_hour:13,.0f}{marker}"
        )
    FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = repairable
    print()
    print(
        "  A factor of four across a range the industry does not agree on.\n"
        "  This is the least certain number in the downtime model and it is\n"
        "  swept rather than asserted."
    )
    print()

    # -- the spare decision ---------------------------------------------------
    print("Is a spare transformer worth $1.9M?")
    print()
    market = durations[Strategy.REPLACE_FROM_MARKET]
    spare = durations[Strategy.REPLACE_FROM_SPARE]
    for rate in (0.002, 0.005, 0.01, 0.02):
        value = spare_value(
            AssetClass.TRANSFORMER,
            spare_capital_usd=gsu_capital,
            annual_failure_rate=rate,
            market_duration=market,
            spare_duration=spare,
            revenue_per_hour_usd=per_hour,
        )
        print(
            f"  {100 * rate:5.1f}%/yr failure rate: avoided PV "
            f"${value.avoided_pv_usd:>11,.0f}, net "
            f"${value.net_pv_usd:>12,.0f}  "
            f"{'worth it' if value.worth_it else 'not worth it'}"
        )
    print()
    example = spare_value(
        AssetClass.TRANSFORMER,
        spare_capital_usd=gsu_capital,
        annual_failure_rate=0.005,
        market_duration=market,
        spare_duration=spare,
        revenue_per_hour_usd=per_hour,
    )
    print(
        f"  Breaks even at {100 * example.breakeven_failure_rate:.2f}%/yr, which is\n"
        "  above the plausible range for a GSU. So on expected value: no."
    )
    print()
    single_loss = market.hours_mid * per_hour
    print(
        f"  And utilities hold one anyway, correctly. A single loss is\n"
        f"  ${single_loss:,.0f} against ${stack.total_usd:,.0f} of annual revenue -\n"
        f"  {single_loss / stack.total_usd:.1f}x a year's revenue. That is a financing\n"
        "  event, not a cost event: it breaches debt service coverage and can\n"
        "  cost the equity the project whatever the insurance recovery\n"
        "  eventually does. Averaging a project-ending loss against twenty-five\n"
        "  years of not having it answers a different question from the one the\n"
        "  lender is asking."
    )
    print()

    # -- the portfolio ---------------------------------------------------------
    print("The whole plant's annual loss distribution")
    print()
    exposures = [
        Exposure(
            "transformer",
            "hail",
            0.005,
            single_loss + gsu_capital,
            note="GSU, no spare - lead-time driven",
        ),
        Exposure("tracker", "wind", 0.02, 450_000.0, severity_cv=0.8),
        Exposure("module", "hail", 0.01, 2_100_000.0, severity_cv=1.2),
        Exposure("inverter_enclosure", "flood", 0.004, 1_800_000.0),
        Exposure("collection_conductor", "wildfire", 0.002, 900_000.0),
    ]
    distribution = aggregate(exposures, years=200_000)
    print(distribution.report(annual_revenue_usd=stack.total_usd))
    print()

    aal_share = (
        exposures[0].expected_annual_usd
        / distribution.analytic_average_annual_usd
    )
    tail_share = distribution.contributions["transformer / hail"]
    print(
        f"  The transformer is {100 * aal_share:.0f}% of the average annual loss and "
        f"{100 * tail_share:.0f}% of the\n"
        "  1-in-100 tail. Tail risk concentrates on the lead-time-driven asset,\n"
        "  which is the one a replacement-cost schedule makes look cheapest."
    )
    print()

    penalty = correlated_tail_penalty(distribution, clustering=2.0)
    print(
        f"  Clustering events two-to-one raises the 1-in-100 TVaR from "
        f"${penalty['independent_tvar_usd']:,.0f} to "
        f"${penalty['clustered_tvar_usd']:,.0f} ({penalty['ratio']:.2f}x) at an\n"
        f"  unchanged average annual loss of "
        f"${penalty['average_annual_unchanged']:,.0f}. That is a floor on the real\n"
        "  effect, not an estimate of it: clumping one exposure is the weak half\n"
        "  of the problem, and a hailstorm taking modules, trackers and\n"
        "  enclosures at once is the strong half."
    )
    print()

    contract = to_rsk_portfolio(
        exposures, plant_id="reference-100mw", annual_revenue_usd=stack.total_usd
    )
    print(
        f"  Hand-off to rsk: {len(contract['exposures'])} exposures, schema "
        f"{contract['schema']}, carrying this\n"
        f"  module's own independent 1-in-100 TVaR of "
        f"${contract['independent_tvar_100_usd']:,.0f} from "
        f"{contract['independent_tvar_100_samples']:,} tail samples, so that a\n"
        "  correlated result coming back below it would indicate an error on\n"
        "  one side - and so the other side can see how tight the comparison is."
    )


if __name__ == "__main__":
    main()

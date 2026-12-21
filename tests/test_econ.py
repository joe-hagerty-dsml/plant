"""Economics, and the conventions that decide the answer.

The arithmetic here is a spreadsheet's worth. The tests are about the
conventions, because that is where the money is: a levelized cost with an
undiscounted denominator is 40-60% low, a nominal rate on real cash flows is
30-50% off, the investment credit reduces the depreciable basis by half, and
multiplying nameplate by a capacity price overstates capacity revenue by two
to five times. Each of those produces a plausible number, which is exactly why
each is tested rather than documented.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.econ.dispatch import (
    FORESIGHT_HAIRCUT,
    arbitrage_value,
    cannibalization,
    captured_price,
    spread_hurdle,
    value_factor,
)
from plant.econ.finance import (
    FEDERAL_TAX_RATE,
    MACRS_5_YEAR,
    Basis,
    CashFlow,
    capital_recovery_factor,
    credit_comparison,
    depreciation_schedule,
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
    MarketStructure,
    allocate_upgrade,
    revenue_stack,
)


def a_flow(years: int = 25, *, revenue: bool = False) -> CashFlow:
    energy = 200_000.0 * (1.0 - 0.005) ** np.arange(years)
    cost = np.full(years, 1_900_000.0)
    return CashFlow(
        capital_usd=120e6,
        annual_cost_usd=cost,
        annual_energy_mwh=energy,
        annual_revenue_usd=np.full(years, 9e6) if revenue else None,
    )


# --------------------------------------------------------------------------
# Discounting conventions
# --------------------------------------------------------------------------


class TestConventions:
    def test_fisher_not_addition(self):
        """``(1+n) = (1+r)(1+i)``, not ``n = r + i``.

        At 6% real and 2.5% inflation the shortcut gives 8.5% and the answer
        is 8.65%. Small, free to get right, and the round trip has to close.
        """
        nominal = real_to_nominal(0.06, 0.025)
        assert nominal == pytest.approx(0.0865, abs=1e-4)
        assert nominal > 0.06 + 0.025
        assert nominal_to_real(nominal, 0.025) == pytest.approx(0.06, rel=1e-12)

    def test_mixing_bases_is_refused(self):
        """The 30-50% error that produces an entirely plausible number."""
        flow = a_flow()
        assert flow.basis is Basis.REAL
        with pytest.raises(ValueError, match="2 to 3 point error"):
            lcoe(flow, rate=0.0865, basis=Basis.NOMINAL)

    def test_capital_recovery_factor_handles_a_zero_rate(self):
        """A sensitivity sweep through zero is a reasonable thing to run, and
        the general formula divides by zero there."""
        assert capital_recovery_factor(0.0, 20) == pytest.approx(1 / 20)
        assert capital_recovery_factor(1e-15, 20) == pytest.approx(1 / 20)
        # And matches the annuity identity elsewhere.
        rate, years = 0.08, 20
        factor = capital_recovery_factor(rate, years)
        assert present_value(np.full(years, factor), rate) == pytest.approx(1.0)

    def test_mid_year_discounting_is_worth_about_half_a_year(self):
        amounts = np.full(20, 1.0)
        end = present_value(amounts, 0.08)
        mid = present_value(amounts, 0.08, mid_year=True)
        assert mid > end
        assert mid / end == pytest.approx(np.sqrt(1.08), rel=1e-12)


# --------------------------------------------------------------------------
# LCOE
# --------------------------------------------------------------------------


class TestLCOE:
    def test_the_denominator_is_discounted(self):
        """The single most common error in the literature.

        Leaving the energy undiscounted understates LCOE by 40-60% at
        realistic rates. This pins both the direction and the magnitude.
        """
        flow = a_flow()
        rate = 0.08
        correct = lcoe(flow, rate=rate, basis=Basis.REAL)

        cost_pv = flow.capital_usd + present_value(flow.annual_cost_usd, rate)
        wrong = cost_pv / float(np.sum(flow.annual_energy_mwh))

        assert wrong < correct
        understatement = 1.0 - wrong / correct
        assert 0.40 < understatement < 0.65, (
            f"expected a 40-65% understatement, got {understatement:.0%}"
        )

    def test_it_is_the_price_that_zeroes_net_present_value(self):
        """The definition, checked rather than asserted.

        If LCOE is the constant price per MWh that makes NPV zero, then
        selling at exactly that price must produce an NPV of zero. This is
        the test that would catch a discount factor applied to one side and
        not the other.
        """
        flow = a_flow()
        rate = 0.07
        price = lcoe(flow, rate=rate, basis=Basis.REAL)
        revenue = flow.annual_energy_mwh * price
        priced = CashFlow(
            capital_usd=flow.capital_usd,
            annual_cost_usd=flow.annual_cost_usd,
            annual_energy_mwh=flow.annual_energy_mwh,
            annual_revenue_usd=revenue,
        )
        assert npv(priced, rate=rate, basis=Basis.REAL) == pytest.approx(
            0.0, abs=1e-6 * flow.capital_usd
        )

    def test_a_higher_discount_rate_raises_it(self):
        flow = a_flow()
        values = [
            lcoe(flow, rate=r, basis=Basis.REAL) for r in (0.03, 0.06, 0.09, 0.12)
        ]
        assert values == sorted(values)

    def test_a_plant_that_generates_nothing_has_no_levelized_cost(self):
        flow = CashFlow(
            capital_usd=1e6,
            annual_cost_usd=np.zeros(10),
            annual_energy_mwh=np.zeros(10),
        )
        with pytest.raises(ValueError, match="generates nothing"):
            lcoe(flow, rate=0.08, basis=Basis.REAL)

    def test_series_of_different_lengths_are_refused(self):
        with pytest.raises(ValueError, match="same length"):
            CashFlow(
                capital_usd=1e6,
                annual_cost_usd=np.zeros(10),
                annual_energy_mwh=np.zeros(11),
            )


class TestReturnMetrics:
    def test_npv_requires_revenue_rather_than_assuming_it(self):
        with pytest.raises(ValueError, match="needs revenue"):
            npv(a_flow(), rate=0.08, basis=Basis.REAL)

    def test_irr_zeroes_the_net_present_value(self):
        flow = a_flow(revenue=True)
        rate = irr(flow)
        assert npv(flow, rate=rate, basis=Basis.REAL) == pytest.approx(
            0.0, abs=1.0
        )

    def test_a_bad_project_has_a_deeply_negative_irr_not_an_error(self):
        """A project that recovers a tenth of its capital does have an
        internal rate of return. It is about -20%, it is mathematically
        correct, and refusing to report it would be wrong — the first version
        of this test asserted an error here and the premise was simply wrong.
        """
        flow = CashFlow(
            capital_usd=1e9,
            annual_cost_usd=np.full(10, 1e6),
            annual_energy_mwh=np.full(10, 1.0),
            annual_revenue_usd=np.full(10, 2e6),
        )
        rate = irr(flow)
        assert rate < -0.1
        assert npv(flow, rate=rate, basis=Basis.REAL) == pytest.approx(
            0.0, abs=1e-3 * flow.capital_usd
        )

    def test_a_project_that_never_earns_anything_has_no_irr(self):
        """The genuinely root-free case: net cash flow negative in every year,
        so net present value is negative at every rate and no root exists.
        Returning a number here would be inventing one."""
        flow = CashFlow(
            capital_usd=1e6,
            annual_cost_usd=np.full(10, 2e6),
            annual_energy_mwh=np.full(10, 1.0),
            annual_revenue_usd=np.full(10, 1e6),
        )
        with pytest.raises(ValueError, match="never recovers"):
            irr(flow)

    def test_sign_changes_warns_about_multiple_roots(self):
        """A storage project with an augmentation capital event has two sign
        changes and can have two internal rates of return, both correct and
        neither meaningful alone."""
        revenue = np.full(20, 9e6)
        cost = np.full(20, 1.9e6)
        cost[9] = 40e6  # augmentation
        flow = CashFlow(
            capital_usd=120e6,
            annual_cost_usd=cost,
            annual_energy_mwh=np.full(20, 200_000.0),
            annual_revenue_usd=revenue,
        )
        assert sign_changes(flow) > 1
        assert sign_changes(a_flow(revenue=True)) == 1

    def test_payback_returns_none_rather_than_the_project_life(self):
        """'Payback in year 25 of a 25 year project' and 'never pays back' are
        different statements."""
        flow = CashFlow(
            capital_usd=1e9,
            annual_cost_usd=np.zeros(10),
            annual_energy_mwh=np.full(10, 1.0),
            annual_revenue_usd=np.full(10, 1e6),
        )
        assert payback_year(flow) is None

    def test_payback_interpolates_within_the_crossing_year(self):
        flow = CashFlow(
            capital_usd=250.0,
            annual_cost_usd=np.zeros(10),
            annual_energy_mwh=np.full(10, 1.0),
            annual_revenue_usd=np.full(10, 100.0),
        )
        assert payback_year(flow) == pytest.approx(2.5)


# --------------------------------------------------------------------------
# Tax
# --------------------------------------------------------------------------


class TestTax:
    def test_macrs_sums_to_the_whole_basis(self):
        assert sum(MACRS_5_YEAR) == pytest.approx(1.0, abs=1e-9)

    def test_the_itc_reduces_the_depreciable_basis_by_half_the_credit(self):
        """IRC §50(c)(3). Claiming the full credit and depreciating the full
        capital cost double-counts about 3% of capital at a 21% rate, and
        both halves are individually correct."""
        capital = 100e6
        without = depreciation_schedule(capital, itc_fraction=0.0)
        with_itc = depreciation_schedule(capital, itc_fraction=0.30)
        assert with_itc.sum() == pytest.approx(
            without.sum() * (1.0 - 0.15), rel=1e-12
        )
        # The error is worth about 3% of capital.
        assert (without.sum() - with_itc.sum()) / capital == pytest.approx(
            0.15 * FEDERAL_TAX_RATE, rel=1e-12
        )

    def test_there_is_no_way_to_skip_the_basis_reduction(self):
        """Not an optional argument. It is not optional in the statute, and
        making it optional here would mean someone turns it off."""
        import inspect

        params = inspect.signature(depreciation_schedule).parameters
        assert not any(
            "skip" in name or "reduce" in name or "apply" in name for name in params
        )

    def test_the_credits_cross_over_at_a_capacity_factor(self):
        """They are mutually exclusive and the choice turns on capacity
        factor, because the ITC scales with capital and the PTC with energy."""
        kwargs = {"capital_usd": 120e6, "rated_mw": 100.0, "rate": 0.06}
        low = credit_comparison(capacity_factor=0.12, **kwargs)
        high = credit_comparison(capacity_factor=0.45, **kwargs)
        assert low.better == "ITC"
        assert high.better == "PTC"
        assert low.crossover_capacity_factor == pytest.approx(
            high.crossover_capacity_factor, rel=1e-12
        )
        crossing = low.crossover_capacity_factor
        assert crossing is not None and 0.15 < crossing < 0.35

    def test_the_crossover_moves_with_the_discount_rate(self):
        """Because the PTC arrives over ten years and the ITC arrives at
        once, a higher discount rate favours the ITC."""
        crossings = [
            credit_comparison(
                capital_usd=120e6, rated_mw=100.0, capacity_factor=0.25, rate=r
            ).crossover_capacity_factor
            for r in (0.04, 0.08, 0.12)
        ]
        assert all(c is not None for c in crossings)
        assert crossings == sorted(crossings), (
            "a higher discount rate must raise the capacity factor at which "
            "the PTC starts to win"
        )

    def test_degradation_reduces_the_production_credit(self):
        base = credit_comparison(
            capital_usd=120e6,
            rated_mw=100.0,
            capacity_factor=0.25,
            rate=0.06,
            degradation_per_year=0.0,
        )
        degraded = credit_comparison(
            capital_usd=120e6,
            rated_mw=100.0,
            capacity_factor=0.25,
            rate=0.06,
            degradation_per_year=0.005,
        )
        assert degraded.ptc_pv_usd < base.ptc_pv_usd
        loss = 1.0 - degraded.ptc_pv_usd / base.ptc_pv_usd
        assert 0.015 < loss < 0.035, f"about 2.5% over ten years, got {loss:.1%}"

    def test_the_tax_equity_sketch_says_it_is_an_upper_bound(self):
        """A dictionary key is harder to ignore than a docstring."""
        sketch = tax_equity_sketch(capital_usd=120e6)
        assert "caveat" in sketch
        assert "80-90%" in str(sketch["caveat"])
        assert 0.30 < sketch["fraction_of_capital"] < 0.60


# --------------------------------------------------------------------------
# Markets
# --------------------------------------------------------------------------


class TestCapacityMarkets:
    def test_units_are_carried_rather_than_normalized(self):
        """PJM and MISO clear in $/MW-day, ISO-NE and NYISO in $/kW-month.
        Converting silently would be a factor-of-thirty error available at any
        time."""
        units = {m.units for m in CAPACITY_MARKETS.values()}
        assert len(units) > 1, "the units genuinely differ and must stay on the record"
        for market in CAPACITY_MARKETS.values():
            annual = market.usd_per_kw_year()
            assert 0.0 <= annual < 200.0, f"{market.iso}: ${annual}/kW-yr"

    def test_the_unit_conversion_is_right(self):
        pjm = CAPACITY_MARKETS["PJM"]
        assert pjm.units == "$/MW-day"
        assert pjm.usd_per_kw_year(0.5) == pytest.approx(
            pjm.price_mid * 365.0 / 1000.0
        )
        isone = CAPACITY_MARKETS["ISO-NE"]
        assert isone.units == "$/kW-month"
        assert isone.usd_per_kw_year(0.5) == pytest.approx(isone.price_mid * 12.0)

    def test_an_energy_only_market_pays_zero_capacity(self):
        """By design rather than by omission."""
        ercot = CAPACITY_MARKETS["ERCOT"]
        assert ercot.structure is MarketStructure.ENERGY_ONLY
        assert ercot.usd_per_kw_year() == 0.0
        assert "design" in ercot.note


class TestAccreditation:
    def test_every_curve_falls_with_penetration(self):
        for name, curve in ACCREDITATION.items():
            values = [curve.credit(p) for p in (0.0, 0.1, 0.2, 0.4)]
            assert values == sorted(values, reverse=True), name

    def test_solar_saturates_hardest_and_gas_barely_at_all(self):
        """The ordering is the finding. A resource saturates the hours it is
        good at, and solar is good at the narrowest set of hours."""
        drops = {
            name: curve.at_low_penetration - curve.at_high_penetration
            for name, curve in ACCREDITATION.items()
        }
        assert drops["solar_fixed"] > drops["storage_4h"] > drops["gas_cc"]
        assert drops["gas_cc"] < 0.05

    def test_tracking_is_worth_capacity_credit_over_fixed_tilt(self):
        """One of the few cases where a plant design choice changes a capacity
        payment: tracking holds output later into the afternoon."""
        fixed = ACCREDITATION["solar_fixed"]
        tracking = ACCREDITATION["solar_tracking"]
        for penetration in (0.0, 0.1, 0.2):
            assert tracking.credit(penetration) > fixed.credit(penetration)

    def test_longer_storage_saturates_more_slowly(self):
        four = ACCREDITATION["storage_4h"]
        eight = ACCREDITATION["storage_8h"]
        assert eight.credit(0.2) > four.credit(0.2)
        assert eight.at_high_penetration > four.at_high_penetration


class TestRevenueStack:
    def test_capacity_is_accredited_not_nameplate(self):
        """The largest error available in renewable revenue modelling."""
        stack = revenue_stack(
            iso="PJM",
            technology="solar_tracking",
            nameplate_mw=100.0,
            annual_energy_mwh=200_000.0,
            captured_price_usd_per_mwh=38.0,
            penetration_pu=0.30,
        )
        assert stack.accredited_mw < 0.25 * stack.nameplate_mw
        naive = (
            stack.nameplate_mw * 1000.0 * CAPACITY_MARKETS["PJM"].usd_per_kw_year()
        )
        assert naive / stack.capacity_usd > 4.0
        assert any("overstate" in n for n in stack.notes)

    def test_omitting_penetration_is_flagged_as_optimistic(self):
        stack = revenue_stack(
            iso="PJM",
            technology="storage_4h",
            nameplate_mw=100.0,
            annual_energy_mwh=120_000.0,
            captured_price_usd_per_mwh=45.0,
        )
        assert any("optimistic" in n for n in stack.notes)

    def test_energy_only_says_where_the_adequacy_value_went(self):
        stack = revenue_stack(
            iso="ERCOT",
            technology="solar_tracking",
            nameplate_mw=100.0,
            annual_energy_mwh=200_000.0,
            captured_price_usd_per_mwh=38.0,
            penetration_pu=0.15,
        )
        assert stack.capacity_usd == 0.0
        assert any("scarcity" in n for n in stack.notes)

    def test_unknown_iso_or_technology_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="Known"):
            revenue_stack(
                iso="NOWHERE",
                technology="solar_tracking",
                nameplate_mw=1.0,
                annual_energy_mwh=1.0,
                captured_price_usd_per_mwh=1.0,
            )
        with pytest.raises(KeyError, match="Known"):
            revenue_stack(
                iso="PJM",
                technology="fusion",
                nameplate_mw=1.0,
                annual_energy_mwh=1.0,
                captured_price_usd_per_mwh=1.0,
            )


class TestUpgradeAllocation:
    def test_a_fully_credited_upgrade_is_not_free(self):
        """The credit is repaid over years without interest, so its present
        value is well below its face value. Reporting the undiscounted net
        cost of zero would be the error."""
        allocation = allocate_upgrade(
            20e6, structure=MarketStructure.CENTRAL_CAPACITY
        )
        assert allocation.net_cost_usd == pytest.approx(0.0)
        pv = allocation.present_value_usd(0.06)
        assert pv > 0.10 * 20e6, "a five-year interest-free repayment is not free"
        assert pv < 0.30 * 20e6

    def test_a_higher_discount_rate_costs_more(self):
        allocation = allocate_upgrade(
            20e6, structure=MarketStructure.CENTRAL_CAPACITY
        )
        values = [allocation.present_value_usd(r) for r in (0.04, 0.08, 0.12)]
        assert values == sorted(values)

    def test_vertical_integration_is_a_different_mechanism(self):
        allocation = allocate_upgrade(
            20e6, structure=MarketStructure.VERTICALLY_INTEGRATED
        )
        assert allocation.generator_funds_usd == 0.0
        assert "rate-based" in allocation.note
        assert "regulatory determination" in allocation.note


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------


def a_price_year(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hours = np.arange(8760)
    daily = 20.0 * np.sin(2 * np.pi * (hours % 24 - 8) / 24)
    return np.maximum(40.0 + daily + rng.normal(0.0, 7.0, hours.size), 0.0)


class TestCapturedPrice:
    def test_misaligned_series_are_refused(self):
        """Misalignment produces a plausible wrong answer rather than a
        crash, which is why it is checked."""
        with pytest.raises(ValueError, match="Misaligned"):
            captured_price(np.ones(10), np.ones(11))

    def test_generating_into_the_peak_beats_the_average(self):
        prices = np.array([10.0, 10.0, 100.0, 100.0])
        peak_following = np.array([0.0, 0.0, 1.0, 1.0])
        flat = np.ones(4)
        assert value_factor(prices, peak_following) > 1.0
        assert value_factor(prices, flat) == pytest.approx(1.0)

    def test_cannibalization_curves_fall_and_solar_falls_furthest(self):
        for tech in ("solar", "wind", "storage"):
            values = [cannibalization(tech, p) for p in (0.0, 0.1, 0.3, 0.5)]
            assert values == sorted(values, reverse=True), tech
        solar_drop = cannibalization("solar", 0.0) - cannibalization("solar", 0.4)
        wind_drop = cannibalization("wind", 0.0) - cannibalization("wind", 0.4)
        assert solar_drop > wind_drop

    def test_storage_starts_above_one_by_construction(self):
        """It exists to sell in expensive hours. A value factor below 1.0
        would mean the dispatch was inverted."""
        assert cannibalization("storage", 0.0) > 1.5
        assert cannibalization("storage", 0.5) > 1.0


class TestArbitrage:
    def test_the_lp_respects_its_bounds(self):
        prices = a_price_year()
        result = arbitrage_value(
            prices, power_mw=100.0, energy_mwh=400.0, round_trip=0.86
        )
        assert result.state_of_charge_mwh.min() >= -1e-6
        assert result.state_of_charge_mwh.max() <= 400.0 + 1e-6
        assert result.charge_mwh.max() <= 100.0 + 1e-6
        assert result.discharge_mwh.max() <= 100.0 + 1e-6

    def test_the_energy_balance_closes(self):
        """Every MWh charged shows up as efficiency-adjusted state of charge."""
        prices = a_price_year()
        result = arbitrage_value(
            prices, power_mw=100.0, energy_mwh=400.0, round_trip=0.86
        )
        efficiency = np.sqrt(0.86)
        implied = 200.0 + np.cumsum(
            efficiency * result.charge_mwh - result.discharge_mwh / efficiency
        )
        assert np.allclose(implied, result.state_of_charge_mwh, atol=1e-6)

    def test_higher_efficiency_earns_more(self):
        prices = a_price_year()
        values = [
            arbitrage_value(
                prices, power_mw=100.0, energy_mwh=400.0, round_trip=rt
            ).gross_usd
            for rt in (0.54, 0.70, 0.86, 0.95)
        ]
        assert values == sorted(values)

    def test_the_spread_hurdle_is_the_efficiency_reciprocal(self):
        assert spread_hurdle(0.86, 30.0) == pytest.approx(30.0 / 0.86 - 30.0)
        # A diabatic CAES hurdle is five times a lithium one.
        assert spread_hurdle(0.54, 30.0) > 5.0 * spread_hurdle(0.86, 30.0)

    def test_a_flat_price_series_earns_nothing(self):
        flat = np.full(168, 40.0)
        result = arbitrage_value(
            flat, power_mw=10.0, energy_mwh=40.0, round_trip=0.86
        )
        assert result.gross_usd == pytest.approx(0.0, abs=1e-6)

    def test_cycle_cost_reduces_cycling(self):
        """And it is what stops the optimizer taking every spread above the
        efficiency hurdle. The default of zero is deliberately wrong."""
        prices = a_price_year()
        cycles = [
            arbitrage_value(
                prices,
                power_mw=100.0,
                energy_mwh=400.0,
                round_trip=0.86,
                cycle_cost_usd_per_mwh=cost,
            ).cycles
            for cost in (0.0, 5.0, 15.0, 30.0)
        ]
        assert cycles == sorted(cycles, reverse=True)
        assert cycles[0] > 1.5 * cycles[-1]

    def test_perfect_foresight_is_reported_as_an_upper_bound(self):
        prices = a_price_year()
        result = arbitrage_value(
            prices, power_mw=100.0, energy_mwh=400.0, round_trip=0.86
        )
        assert result.expected_usd < result.net_usd
        assert result.expected_usd == pytest.approx(
            result.net_usd * FORESIGHT_HAIRCUT
        )
        assert "perfect foresight" in result.describe()

    def test_a_year_solves_quickly(self):
        """The formulation matters: state of charge as an explicit variable
        gives a banded matrix, where the cumulative-sum form needs a dense
        17,520 by 17,520 one and gets killed by the kernel."""
        import time

        prices = a_price_year()
        started = time.perf_counter()
        arbitrage_value(prices, power_mw=100.0, energy_mwh=400.0, round_trip=0.86)
        assert time.perf_counter() - started < 10.0

    def test_an_impossible_initial_state_is_refused(self):
        with pytest.raises(ValueError, match="outside"):
            arbitrage_value(
                a_price_year()[:24],
                power_mw=10.0,
                energy_mwh=40.0,
                round_trip=0.9,
                initial_soc_mwh=100.0,
            )

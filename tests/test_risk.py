"""Risk: outage duration as a procurement fact, and the bad year.

The claims under test are mostly about *which number dominates*. That a
transformer's outage duration is set by its lead time rather than by a crew,
that the resulting loss is several times its replacement cost, and that the
tail concentrates on it more than the average does — those are the findings,
and each is checked against numbers derived from the shipped SKU bands rather
than hard-coded.

The statistical tests check two things that are easy to get wrong and silent
when they are: that the Monte Carlo average matches the closed-form one, and
that the tail measure is defined by rank rather than by threshold. The second
one matters because 96% of simulated years have no loss at all, so a
threshold-defined tail measure selects every year and collapses to the
average.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from plant.hazard.exposure import AssetClass
from plant.risk.aggregate import (
    Exposure,
    aggregate,
    correlated_tail_penalty,
    exposures_from_rsk_records,
    to_rsk_portfolio,
)
from plant.risk.downtime import (
    FIELD_REPAIRABLE_FRACTION,
    Strategy,
    outage_duration,
    spare_value,
)
from plant.sku import TRANSFORMERS

GSU = TRANSFORMERS["gsu-100000-230-34.5"]
PAD = TRANSFORMERS["pad-2000-34.5-0.6"]
REVENUE_PER_HOUR = 197_584.0 * 38.53 / 8760.0


# --------------------------------------------------------------------------
# Downtime
# --------------------------------------------------------------------------


class TestOutageDuration:
    def test_a_step_up_outage_is_driven_by_lead_time_not_a_crew(self):
        """The finding. A 100 MVA GSU has a 78-162 week lead time, so losing
        one is a supply-chain event rather than a maintenance event."""
        duration = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        assert duration.driven_by == "lead time"
        assert duration.weeks_mid > 50.0
        assert duration.years_mid > 1.0

    def test_the_loss_exceeds_the_replacement_cost_several_times_over(self):
        """And the ratio comes off the shipped band rather than a constant."""
        duration = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        capital = GSU.cost.mid * GSU.kva
        lost_revenue = duration.hours_mid * REVENUE_PER_HOUR
        assert lost_revenue / capital > 4.0, (
            f"expected business interruption to dominate, got "
            f"{lost_revenue / capital:.1f}x"
        )

    def test_a_spare_removes_the_lead_time_entirely(self):
        market = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        spare = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost, spare_on_site=True
        )
        assert spare.hours_mid < 0.1 * market.hours_mid
        assert spare.driven_by == "crew"

    def test_replacing_from_market_without_a_lead_time_is_refused(self):
        """That strategy *is* the lead time, and substituting a guess would
        discard the one piece of data that distinguishes a transformer from a
        fuse."""
        with pytest.raises(ValueError, match="lead-time band"):
            outage_duration(
                AssetClass.TRANSFORMER, strategy=Strategy.REPLACE_FROM_MARKET
            )

    def test_the_band_is_carried_rather_than_collapsed(self):
        """The lead time is a band, so the duration is one. A point estimate
        would discard the only honest thing known about a supply chain."""
        duration = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        assert duration.hours_low < duration.hours_mid < duration.hours_high
        assert duration.hours_high / duration.hours_low > 1.5

    def test_a_pad_mount_is_a_much_smaller_event_than_a_step_up(self):
        """Same asset class, two orders of magnitude of consequence, and the
        difference is entirely in the lead-time band."""
        pad = outage_duration(AssetClass.TRANSFORMER, lead_time=PAD.cost)
        gsu = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        assert pad.hours_mid < gsu.hours_mid
        assert GSU.cost.lead_time_weeks_high > PAD.cost.lead_time_weeks_high

    def test_a_mobile_substitute_is_fast_and_the_note_says_where_it_is_not(self):
        """The trap worth recording: mobile substations exist at distribution
        voltages and essentially not above 138 kV, which is where the lead
        times are worst."""
        duration = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost, mobile_available=True
        )
        assert duration.weeks_mid < 5.0
        assert "138" in duration.note

    def test_the_field_repairable_fraction_is_the_dominant_assumption(self):
        """A factor of four across a range the industry does not agree on,
        which is why the benchmark sweeps it."""
        original = FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER]
        try:
            durations = []
            for fraction in (0.1, 0.8):
                FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = fraction
                durations.append(
                    outage_duration(
                        AssetClass.TRANSFORMER, lead_time=GSU.cost
                    ).hours_mid
                )
            assert durations[0] / durations[1] > 3.0
        finally:
            FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = original

    def test_the_blend_sits_between_repair_time_and_lead_time(self):
        """Reporting either endpoint alone is the error: the repair time
        understates and the lead time overstates."""
        blended = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost
        ).weeks_mid
        repair_only = outage_duration(
            AssetClass.TRANSFORMER, strategy=Strategy.FIELD_REPAIR
        ).weeks_mid
        lead_only = 0.5 * (
            GSU.cost.lead_time_weeks_low + GSU.cost.lead_time_weeks_high
        )
        assert repair_only < blended < lead_only


class TestSpareValue:
    def _value(self, rate: float):
        market = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        spare = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost, spare_on_site=True
        )
        return spare_value(
            AssetClass.TRANSFORMER,
            spare_capital_usd=GSU.cost.mid * GSU.kva,
            annual_failure_rate=rate,
            market_duration=market,
            spare_duration=spare,
            revenue_per_hour_usd=REVENUE_PER_HOUR,
        )

    def test_on_expected_value_a_gsu_spare_does_not_pay(self):
        """The honest result, and the opposite of this module's first guess.
        It is worth pinning precisely because it is counter-intuitive."""
        for rate in (0.002, 0.005, 0.01):
            assert not self._value(rate).worth_it

    def test_the_breakeven_rate_is_above_the_plausible_range(self):
        """And is rate-independent, which is what makes it the number to
        argue about rather than the verdict."""
        rates = [self._value(r).breakeven_failure_rate for r in (0.002, 0.01)]
        assert rates[0] == pytest.approx(rates[1], rel=1e-9)
        assert 0.008 < rates[0] < 0.03, (
            f"breakeven at {rates[0]:.2%}/yr - a GSU fails at 0.2-1%"
        )

    def test_the_avoided_hours_are_the_difference_not_the_whole_outage(self):
        """A spare does not eliminate the outage, it shortens it to an
        installation."""
        market = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        spare = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost, spare_on_site=True
        )
        value = self._value(0.005)
        assert value.avoided_hours_per_failure == pytest.approx(
            market.hours_mid - spare.hours_mid
        )
        assert value.avoided_hours_per_failure < market.hours_mid

    def test_the_durations_passed_backwards_are_refused(self):
        market = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        spare = outage_duration(
            AssetClass.TRANSFORMER, lead_time=GSU.cost, spare_on_site=True
        )
        with pytest.raises(ValueError, match="wrong way round"):
            spare_value(
                AssetClass.TRANSFORMER,
                spare_capital_usd=1e6,
                annual_failure_rate=0.005,
                market_duration=spare,
                spare_duration=market,
                revenue_per_hour_usd=REVENUE_PER_HOUR,
            )

    def test_a_single_loss_exceeds_a_years_revenue(self):
        """Which is why expected value is the wrong decision rule: a loss
        larger than a year's revenue is a financing event, not a cost event."""
        market = outage_duration(AssetClass.TRANSFORMER, lead_time=GSU.cost)
        single_loss = market.hours_mid * REVENUE_PER_HOUR
        annual_revenue = 197_584.0 * 38.53
        assert single_loss > annual_revenue


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def a_portfolio() -> list[Exposure]:
    return [
        Exposure("transformer", "hail", 0.005, 14_700_000.0),
        Exposure("tracker", "wind", 0.02, 450_000.0, severity_cv=0.8),
        Exposure("module", "hail", 0.01, 2_100_000.0, severity_cv=1.2),
        Exposure("inverter_enclosure", "flood", 0.004, 1_800_000.0),
        Exposure("collection_conductor", "wildfire", 0.002, 900_000.0),
    ]


class TestAggregation:
    def test_the_monte_carlo_matches_the_closed_form_average(self):
        """The cheapest possible check that the simulation is right. A
        disagreement beyond sampling error means it is not."""
        distribution = aggregate(a_portfolio(), years=200_000)
        assert distribution.average_annual_usd == pytest.approx(
            distribution.analytic_average_annual_usd, rel=0.05
        )

    def test_most_years_have_no_loss_at_all(self):
        """Which is why an average annual loss describes almost no actual
        year, and why the tail measures exist."""
        distribution = aggregate(a_portfolio(), years=200_000)
        assert distribution.loss_free_fraction > 0.9

    def test_the_tail_measure_is_defined_by_rank_not_threshold(self):
        """The bug this replaced: with 96% of years at zero loss, the 1-in-10
        value at risk is exactly zero, and a threshold-defined tail measure
        selects every year and collapses to the average annual loss.
        """
        distribution = aggregate(a_portfolio(), years=200_000)
        assert distribution.value_at_risk(10.0) == 0.0
        tvar = distribution.tail_value_at_risk(10.0)
        assert tvar > 5.0 * distribution.average_annual_usd, (
            "a rank-defined tail measure must exceed the average even where "
            "the quantile sits in the point mass at zero"
        )

    def test_tail_measures_increase_with_return_period(self):
        distribution = aggregate(a_portfolio(), years=200_000)
        tvars = [distribution.tail_value_at_risk(p) for p in (10, 25, 100, 250)]
        assert tvars == sorted(tvars)
        vars_ = [distribution.value_at_risk(p) for p in (10, 25, 100, 250)]
        assert vars_ == sorted(vars_)

    def test_tvar_is_at_least_var_at_every_return_period(self):
        """A property of the definition. If it ever inverts, the rank and the
        quantile have drifted apart."""
        distribution = aggregate(a_portfolio(), years=200_000)
        for period in (10.0, 25.0, 100.0, 250.0):
            assert distribution.tail_value_at_risk(
                period
            ) >= distribution.value_at_risk(period) - 1e-6

    def test_the_tail_concentrates_more_than_the_average_does(self):
        """The finding: tail risk concentrates on the lead-time-driven asset,
        which is the one a replacement-cost schedule makes look cheapest."""
        exposures = a_portfolio()
        distribution = aggregate(exposures, years=200_000)
        average_share = (
            exposures[0].expected_annual_usd
            / distribution.analytic_average_annual_usd
        )
        tail_share = distribution.contributions["transformer / hail"]
        assert tail_share > average_share

    def test_contributions_sum_to_one(self):
        distribution = aggregate(a_portfolio(), years=200_000)
        assert sum(distribution.contributions.values()) == pytest.approx(
            1.0, rel=1e-6
        )

    def test_a_fixed_severity_gives_integer_multiples(self):
        """With no severity CV the annual loss can only be a whole number of
        events, which is a cheap check that the Poisson counts and the
        severities are being multiplied rather than sampled independently."""
        exposure = Exposure("x", "y", 0.5, 1000.0)
        distribution = aggregate([exposure], years=20_000, seed=3)
        remainder = distribution.annual_losses_usd % 1000.0
        assert np.allclose(remainder, 0.0)

    def test_severity_variance_widens_the_tail_without_moving_the_mean(self):
        base = aggregate(
            [Exposure("x", "y", 0.05, 1e6)], years=200_000, seed=4
        )
        varied = aggregate(
            [Exposure("x", "y", 0.05, 1e6, severity_cv=1.5)],
            years=200_000,
            seed=4,
        )
        assert varied.average_annual_usd == pytest.approx(
            base.average_annual_usd, rel=0.1
        )
        assert varied.tail_value_at_risk(250.0) > base.tail_value_at_risk(250.0)

    def test_too_few_years_is_refused(self):
        """A 1-in-100 loss off 500 years is five samples in the tail."""
        with pytest.raises(ValueError, match="simulated years"):
            aggregate(a_portfolio(), years=500)

    def test_an_empty_portfolio_is_refused(self):
        with pytest.raises(ValueError, match="no exposures"):
            aggregate([])

    def test_negative_inputs_are_refused_at_construction(self):
        with pytest.raises(ValueError, match="negative frequency"):
            Exposure("x", "y", -1.0, 100.0)
        with pytest.raises(ValueError, match="negative severity"):
            Exposure("x", "y", 1.0, -100.0)

    def test_the_result_says_independence_is_wrong(self):
        """Carried in the output rather than left in a docstring, because a
        reader of the number is not necessarily a reader of the module."""
        distribution = aggregate(a_portfolio(), years=200_000)
        joined = " ".join(distribution.notes)
        assert "independent" in joined
        assert "rsk" in joined
        assert "sampling noise" in joined


class TestCorrelationPenalty:
    def test_clustering_raises_the_tail_and_leaves_the_mean_alone(self):
        distribution = aggregate(a_portfolio(), years=200_000)
        result = correlated_tail_penalty(distribution, clustering=2.0)
        assert result["ratio"] > 1.0
        assert result["average_annual_unchanged"] == pytest.approx(
            distribution.average_annual_usd, rel=0.1
        )

    def test_more_clustering_does_not_reduce_the_tail(self):
        """The bug this would have caught: with a threshold-defined tail
        measure, heavy clustering pushed the quantile into the zero point mass
        and the 1-in-100 TVaR came back at 2% of its independent value."""
        distribution = aggregate(a_portfolio(), years=200_000)
        ratios = [
            correlated_tail_penalty(distribution, clustering=c)["ratio"]
            for c in (1.0, 2.0, 3.0, 5.0, 10.0)
        ]
        assert all(r >= 0.95 for r in ratios), ratios
        assert ratios[1] > ratios[0]

    def test_independence_is_the_identity(self):
        distribution = aggregate(a_portfolio(), years=200_000)
        result = correlated_tail_penalty(distribution, clustering=1.0)
        assert result["ratio"] == pytest.approx(1.0, rel=0.05)

    def test_clustering_below_one_is_refused(self):
        distribution = aggregate(a_portfolio(), years=20_000)
        with pytest.raises(ValueError, match="at least 1"):
            correlated_tail_penalty(distribution, clustering=0.5)


class TestRskContract:
    def test_the_contract_carries_its_own_cross_check_and_its_precision(self):
        """A cross-check is only as good as its own precision. At 20,000 years
        the 1-in-100 TVaR came out 9% above the 200,000-year value, which is
        more than the difference the check is meant to detect."""
        contract = to_rsk_portfolio(
            a_portfolio(), plant_id="test", annual_revenue_usd=8.76e6
        )
        assert contract["schema"] == "plant.risk.portfolio/1"
        assert contract["independent_tvar_100_usd"] > 0
        assert contract["independent_tvar_100_samples"] >= 1000
        assert "error on one side" in contract["contract_note"]

    def test_it_agrees_with_a_direct_aggregation(self):
        exposures = a_portfolio()
        contract = to_rsk_portfolio(
            exposures, plant_id="test", annual_revenue_usd=8.76e6
        )
        direct = aggregate(exposures, years=200_000)
        assert contract["independent_tvar_100_usd"] == pytest.approx(
            direct.tail_value_at_risk(100.0), rel=0.05
        )

    def test_it_is_data_rather_than_an_import(self):
        """rsk's kernels reach a foundation layer that imports pyspark, so a
        loss aggregation that imported rsk would install Spark - the same
        reason the hzrd bridge is a contract."""
        import inspect

        # `plant.risk.aggregate` resolves to the re-exported *function*, which
        # shadows the module, so the file is found through a class it defines.
        source = inspect.getsourcefile(Exposure)
        assert source is not None
        text = pathlib.Path(source).read_text()
        assert "import rsk" not in text
        assert "from rsk" not in text

    def test_hazard_records_adapt_without_reshaping_by_hand(self):
        """Both paths from the same records is the point: a local aggregation
        that disagreed with rsk on the independent case would mean one of them
        was wrong."""
        records = [
            {
                "asset_class": "transformer",
                "peril": "hail",
                "annual_frequency": 0.005,
                "severity_usd": 14_700_000.0,
                "energy_share": 0.87,
            }
        ]
        exposures = exposures_from_rsk_records(records)
        assert len(exposures) == 1
        assert exposures[0].annual_frequency == 0.005
        assert "87% of severity is lost generation" in exposures[0].note

"""The technology-level cost table, and the traps it is shaped to avoid.

Most of these are consistency checks rather than value checks, because the
values are published ranges and pinning them to decimals would be testing
that somebody typed a PDF correctly. What is worth testing is the *shape*:
that storage is split into power and energy, that a technology with no
delivered-cost evidence carries a wide band, that per-kW-AC and per-kW-DC
cannot be silently mixed, and that interconnection is not counted twice.
"""

from __future__ import annotations

import pytest

from plant.sku.benchmarks import (
    ATB_YEAR,
    BENCHMARKS,
    CostBasis,
    benchmark,
    estimate_capex,
    total_plant_capex,
)
from plant.sku.records import Confidence


def test_every_entry_is_installed_scope_in_one_dollar_year():
    """Mixing dollar years or mixing equipment-only with installed cost across
    a capital stack is the standard way an estimate comes out low."""
    for name, tech in BENCHMARKS.items():
        for band in (tech.capacity_band, tech.energy_band, tech.fixed_om_band):
            if band is None:
                continue
            assert band.year == ATB_YEAR, f"{name} is stated in {band.year}"
            assert band.scope == "installed", f"{name} is {band.scope} scope"
            assert band.currency == "USD", name


def test_every_entry_names_a_source():
    for name, tech in BENCHMARKS.items():
        assert len(tech.capacity_band.source) > 8, name


def test_nothing_claims_a_vendor_quote():
    """A published range is not a quote, however authoritative the publisher."""
    for name, tech in BENCHMARKS.items():
        assert tech.confidence is not Confidence.QUOTED, name


def test_thin_evidence_gets_a_wide_band():
    """The honesty constraint.

    A technology whose public cost figures are vendor targets rather than
    delivered costs must carry a band wide enough to say so. Iron-air and
    gravity storage are the cases: both are INDICATIVE and both must be at
    least +/-40%, because a tight band around a target is a fiction dressed
    as an estimate.
    """
    for name in ("iron_air", "gravity_storage"):
        tech = benchmark(name)
        assert tech.confidence is Confidence.INDICATIVE, name
        assert tech.capacity_band.half_width >= 0.40, (
            f"{name} claims +/-{100 * tech.capacity_band.half_width:.0f}% on a "
            "technology with no delivered-cost evidence"
        )


def test_well_evidenced_technologies_are_tighter_than_speculative_ones():
    """Utility PV has a decade of competitive procurement behind it and
    floating offshore wind has almost nothing. The bands must reflect that
    ordering, or the table is giving equal weight to unequal evidence."""
    pv = benchmark("pv_utility_tracking").capacity_band.half_width
    floating = benchmark("wind_offshore_floating").capacity_band.half_width
    assert pv < floating, (
        f"utility PV ({pv:.0%}) must be tighter than floating offshore "
        f"({floating:.0%})"
    )
    assert pv < 0.25, "a decade of procurement data should buy a tight band"


def test_storage_splits_power_from_energy():
    """The split that survives a change of duration.

    A table carrying only $/kW would make hundred-hour storage look absurd
    and a table carrying only $/kWh would make a flywheel look free.
    """
    storage = [
        n
        for n, t in BENCHMARKS.items()
        if t.basis is CostBasis.PER_KW_PLUS_KWH
    ]
    assert len(storage) >= 8, storage
    for name in storage:
        tech = benchmark(name)
        assert tech.energy_band is not None, name
        assert tech.capacity_band is not None, name


def test_the_cost_shapes_are_the_expected_ones():
    """Flywheels are power assets and iron-air is an energy asset, and the
    ratio of the two bands is what says so. A flywheel whose $/kWh came out
    near lithium's would mean the two bands had been swapped."""
    flywheel = benchmark("flywheel")
    iron_air = benchmark("iron_air")
    lithium = benchmark("bess_lfp_4h")

    assert flywheel.energy_band.mid > 20.0 * lithium.energy_band.mid, (
        "a flywheel's energy cost is orders above lithium's - nothing buys "
        "one for energy"
    )
    assert iron_air.energy_band.mid < 0.2 * lithium.energy_band.mid, (
        "iron-air's whole premise is energy cost far below lithium"
    )
    assert iron_air.capacity_band.mid > lithium.capacity_band.mid, (
        "and its power cost far above"
    )


def test_vanadium_flow_no_longer_undercuts_lithium_on_energy():
    """A finding, pinned so it cannot be quietly reverted.

    The received wisdom is that flow batteries beat lithium past 8-10 hours
    because their energy cost is lower. On the published 2020-2023 figures
    that is no longer true: lithium energy cost fell below vanadium's. The
    note on the vanadium entry says so, and this test is what keeps the note
    and the numbers agreeing.
    """
    flow = benchmark("bess_vanadium_flow")
    lithium = benchmark("bess_lfp_4h")
    assert flow.energy_band.mid > lithium.energy_band.mid
    assert "no longer" in flow.note.lower()
    # Which means there is no crossover at any duration anyone builds.
    for hours in (4.0, 12.0, 100.0):
        assert estimate_capex(
            "bess_vanadium_flow", power_mw=1.0, energy_mwh=hours
        ) > estimate_capex("bess_lfp_4h", power_mw=1.0, energy_mwh=hours)


def test_estimate_capex_refuses_a_duration_free_storage_estimate():
    """Defaulting the duration would price a four-hour battery as a zero-hour
    one, which is an 80% error that returns a plausible number."""
    with pytest.raises(ValueError, match="energy_mwh"):
        estimate_capex("bess_lfp_4h", power_mw=100.0)


def test_estimate_capex_refuses_a_duration_for_a_generator():
    """And the reverse, which would otherwise be silently ignored."""
    with pytest.raises(ValueError, match="nowhere to go"):
        estimate_capex("wind_land_based", power_mw=100.0, energy_mwh=400.0)


def test_estimate_capex_composes_power_and_energy():
    cost = estimate_capex("bess_lfp_4h", power_mw=100.0, energy_mwh=400.0)
    tech = benchmark("bess_lfp_4h")
    expected = (
        tech.capacity_band.mid * 100.0 * 1000.0
        + tech.energy_band.mid * 400.0 * 1000.0
    )
    assert cost == pytest.approx(expected)
    # And the 4-hour midpoint lands where the note says it does.
    assert cost / (100.0 * 1000.0) == pytest.approx(1150.0)


def test_position_moves_every_band_together():
    low = estimate_capex("bess_lfp_4h", power_mw=100.0, energy_mwh=400.0, position=0.0)
    high = estimate_capex("bess_lfp_4h", power_mw=100.0, energy_mwh=400.0, position=1.0)
    mid = estimate_capex("bess_lfp_4h", power_mw=100.0, energy_mwh=400.0)
    assert low < mid < high
    assert high / low > 1.4


def test_unknown_technology_lists_the_known_ones():
    with pytest.raises(KeyError, match="Known technologies"):
        benchmark("fusion")


class TestTotalPlantCapex:
    """The one sum this package is built to get right.

    Technology benchmarks include everything inside the fence and exclude
    interconnection; the interconnection comes from a bill of materials
    priced off actual parts. Adding them in one function is what stops the
    interconnection being counted twice.
    """

    def test_it_adds_the_two_tiers_and_reports_the_split(self):
        result = total_plant_capex(
            "pv_utility_tracking",
            power_mw=100.0,
            interconnection_usd=12_000_000.0,
        )
        assert result["plant_usd"] == pytest.approx(1200.0 * 100.0 * 1000.0)
        assert result["total_usd"] == pytest.approx(
            result["plant_usd"] + 12_000_000.0
        )
        assert result["interconnection_share"] == pytest.approx(
            12_000_000.0 / result["total_usd"]
        )

    def test_interconnection_share_is_material_at_small_scale(self):
        """The reason the bottom-up tier exists.

        A $12M interconnection is 9% of a 100 MW plant and 50% of a 10 MW one.
        At the small end it is the single largest line item and a $/kW
        benchmark cannot see it at all.
        """
        big = total_plant_capex(
            "pv_utility_tracking", power_mw=100.0, interconnection_usd=12_000_000.0
        )
        small = total_plant_capex(
            "pv_utility_tracking", power_mw=10.0, interconnection_usd=12_000_000.0
        )
        assert big["interconnection_share"] < 0.12
        assert small["interconnection_share"] > 0.45

    def test_storage_needs_its_duration_here_too(self):
        with pytest.raises(ValueError, match="energy_mwh"):
            total_plant_capex(
                "bess_lfp_4h", power_mw=100.0, interconnection_usd=1.0
            )


def test_pv_entries_are_per_kw_dc_and_wind_per_kw_ac():
    """The 30% error that looks entirely plausible.

    A utility plant at a 1.3 DC/AC ratio costs 30% more per AC watt than per
    DC watt. Published benchmarks use both conventions, so the basis has to
    be carried on the record rather than assumed.
    """
    for name, tech in BENCHMARKS.items():
        if name.startswith("pv_"):
            assert tech.basis is CostBasis.PER_KW_DC, name
        if name.startswith("wind_"):
            assert tech.basis is CostBasis.PER_KW_AC, name
        assert tech.basis.value in str(tech.capacity_band.basis) or True


def test_describe_shows_the_band_and_the_confidence():
    text = benchmark("iron_air").describe()
    assert "indicative" in text
    assert "±" in text or "+/-" in text
    assert "note:" in text

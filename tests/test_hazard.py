"""The hzrd bridge: the contract, the performance channel, and the hand-off.

The performance models here are rate-times-condition, so the tests are about
the condition: does soiling accumulate through a dry spell and stop at a rain
event, does snow leave when the glass warms, does a stow cost exactly the
intervals the wind blew. Those are checkable without agreeing on the rate,
which is the property the models were shaped to have.

The fragility tests are mostly about refusal. An uncalibrated curve produces a
number, and a number is worse than nothing, so most of what
:class:`~plant.hazard.fragility.Fragility` does is decline to answer.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from fixtures import a_central_inverter, a_module
from plant.electrical import Weather, reference_plant, simulate
from plant.hazard import (
    EXPOSURE,
    PERILS,
    AssetClass,
    Channel,
    Derates,
    Fragility,
    HazardForcing,
    Peril,
    assets_for,
    conductor_temperature,
    consequence,
    from_forcing,
    inverter_ambient_derate,
    perils_for,
    read_gold_csv,
    snow_cover,
    soiling,
    stow_derate,
    stow_mask,
    to_rsk_records,
)
from plant.hazard.fragility import FRAGILITY_PRIORS
from plant.hazard.perils import peril_for_column
from plant.sku.passive import CONDUCTORS, TRANSFORMERS


def a_forcing(days: int = 60, **overrides) -> HazardForcing:
    start = np.datetime64("2026-01-01", "D")
    dates = start + np.arange(days).astype("timedelta64[D]")
    met = {
        "precipitation": np.zeros(days),
        "mean_temperature": np.full(days, 15.0),
        "max_temperature": np.full(days, 25.0),
        "min_temperature": np.full(days, 5.0),
        "wind_speed": np.full(days, 3.0),
        "humidity": np.full(days, 40.0),
    }
    met.update(overrides)
    return HazardForcing(dates=dates, met=met, cell="8928308280fffff", source="fixture")


# --------------------------------------------------------------------------
# Perils and the exposure map
# --------------------------------------------------------------------------


def test_every_peril_has_a_spec_and_a_column():
    assert set(PERILS) == set(Peril)
    for peril, spec in PERILS.items():
        assert spec.column, peril
        assert spec.measures, peril


def test_an_ambiguous_index_column_refuses_to_guess():
    """Wind and soil both publish a bare `hazard_index`.

    Which family a table belongs to comes from which table was read, not
    from a column name, and guessing would silently attribute a soil
    saturation index to wind.
    """
    assert peril_for_column("snow_hazard_index") is Peril.SNOW
    with pytest.raises(KeyError, match="has to come from which table"):
        peril_for_column("hazard_index")
    with pytest.raises(KeyError, match="no peril publishes"):
        peril_for_column("not_a_column")


def test_normalized_indices_are_marked_as_such():
    """The distinction the whole bridge turns on.

    A normalized index orders sites and cannot drive physics. Every spec
    says which it is, so a soiling model can refuse the wrong input.
    """
    indexed = {p for p, spec in PERILS.items() if spec.normalized}
    support = {p for p, spec in PERILS.items() if not spec.normalized}
    # Every hazard family publishes a normalized index; the one support
    # model publishes a probability instead, and saying so is the point.
    assert support == {Peril.SNOW_SHEDDING}
    assert Peril.SNOW in indexed
    assert PERILS[Peril.SNOW].physical_inputs  # and names what to use instead


def test_the_exposure_map_is_internally_consistent():
    for entry in EXPOSURE:
        assert isinstance(entry.asset, AssetClass)
        assert isinstance(entry.peril, Peril)
        assert isinstance(entry.channel, Channel)
        assert len(entry.why) > 20, entry  # a reason, not a label


def test_every_asset_class_is_exposed_to_something():
    """An asset with no exposure is either indestructible or forgotten."""
    covered = {e.asset for e in EXPOSURE}
    assert covered == set(AssetClass)


def test_wind_reaches_a_tracker_through_both_channels():
    """A stow and a structural failure are the same peril and different events.

    Listing the pair once would force one of them to be dropped, and the
    dropped one is always the performance channel - which is the one SAM
    has no concept of and the one this package exists for.
    """
    tracker_wind = [e for e in assets_for(Peril.WIND) if e.asset is AssetClass.TRACKER]
    assert {e.channel for e in tracker_wind} == {Channel.PERFORMANCE, Channel.SURVIVAL}


def test_perils_for_filters_by_channel():
    performance = perils_for(AssetClass.MODULE, Channel.PERFORMANCE)
    survival = perils_for(AssetClass.MODULE, Channel.SURVIVAL)
    assert performance and survival
    assert set(performance).isdisjoint(survival)
    assert len(perils_for(AssetClass.MODULE)) == len(performance) + len(survival)


@pytest.mark.skipif(
    not Path(os.path.expanduser("~/Documents/repos/hzrd/src")).exists(),
    reason="no hzrd checkout to compare against",
)
def test_the_peril_columns_match_hzrds_schemas():
    """The column names are transcribed, so they can drift.

    Checked against hzrd's own schema files rather than against an import,
    because importing hzrd's hazard kernels pulls in pyspark through its
    foundation layer - which is the whole reason this bridge is a contract.
    """
    root = Path(os.path.expanduser("~/Documents/repos/hzrd/src/hazard_platform/hazards"))
    for peril, spec in PERILS.items():
        schema = root / str(peril) / "schemas.py"
        if not schema.exists():
            continue
        text = schema.read_text()
        assert f'"{spec.column}"' in text, f"{peril}: {spec.column} not in {schema}"


# --------------------------------------------------------------------------
# The forcing contract
# --------------------------------------------------------------------------


def test_a_gap_in_the_date_axis_is_rejected():
    """A dry-spell integral over a gap invents a loss that never happened."""
    dates = np.array(
        ["2026-01-01", "2026-01-02", "2026-01-05"], dtype="datetime64[D]"
    )
    with pytest.raises(ValueError, match="missing from the series"):
        HazardForcing(dates=dates, met={"precipitation": np.zeros(3)})


def test_dates_must_increase_and_match_the_columns():
    backwards = np.array(["2026-01-02", "2026-01-01"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="strictly increasing"):
        HazardForcing(dates=backwards)
    with pytest.raises(ValueError, match="values for"):
        HazardForcing(
            dates=np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
            met={"precipitation": np.zeros(5)},
        )
    with pytest.raises(TypeError, match="datetime64"):
        HazardForcing(dates=np.arange(3))


def test_require_names_what_is_missing_and_what_is_there():
    forcing = a_forcing()
    (rain,) = forcing.require("precipitation")
    assert rain.shape == (60,)
    with pytest.raises(KeyError, match="time_of_wetness"):
        forcing.require("precipitation", "time_of_wetness")


def test_broadcast_returns_arrays_not_a_forcing():
    """A date axis with each day repeated 24 times is not a date axis.

    So the broadcast is a mapping of columns, and the class that promises a
    gap-free daily axis does not hand back something that breaks it.
    """
    forcing = a_forcing(days=3)
    wide = forcing.broadcast(24)
    assert isinstance(wide, dict)
    assert wide["max_temperature"].size == 72
    assert np.all(wide["max_temperature"] == 25.0)
    with pytest.raises(ValueError, match="at least 1"):
        forcing.broadcast(0)


def test_slicing_a_window_keeps_the_axis_contiguous():
    forcing = a_forcing(days=30)
    window = forcing.slice_dates("2026-01-10", "2026-01-20")
    assert len(window) == 11
    assert str(window.dates[0]) == "2026-01-10"
    with pytest.raises(ValueError, match="no rows between"):
        forcing.slice_dates("2027-01-01", "2027-02-01")


def test_reading_a_gold_csv(tmp_path: Path):
    path = tmp_path / "snow.csv"
    path.write_text(
        "h3_index_res9,date,precipitation,mean_temperature,snow_fraction,"
        "snow_hazard_index\n"
        "8928308280fffff,2026-01-01,12.0,-2.0,1.0,0.81\n"
        "8928308280fffff,2026-01-02,0.0,3.0,0.0,0.22\n"
        "8928308280fffff,2026-01-03,,4.0,0.0,0.15\n"
    )
    forcing = read_gold_csv(path, peril=Peril.SNOW)
    assert len(forcing) == 3
    assert forcing.cell == "8928308280fffff"
    assert forcing.met["precipitation"][0] == 12.0
    # A blank cell is nan, not a dropped row: dropping it would gap the axis.
    assert np.isnan(forcing.met["precipitation"][2])
    assert forcing.index(Peril.SNOW)[0] == pytest.approx(0.81)
    assert "snow_fraction" in forcing.met


def test_a_multi_cell_export_refuses_to_average(tmp_path: Path):
    """Averaging a grid into a site gives a plausible number for nowhere."""
    path = tmp_path / "two.csv"
    path.write_text(
        "h3_index_res9,date,precipitation\n"
        "cell-a,2026-01-01,1.0\n"
        "cell-b,2026-01-01,2.0\n"
    )
    with pytest.raises(ValueError, match="Pass cell="):
        read_gold_csv(path)
    forcing = read_gold_csv(path, cell="cell-b")
    assert forcing.met["precipitation"][0] == 2.0

    with pytest.raises(ValueError, match="no rows for"):
        read_gold_csv(path, cell="cell-z")


# --------------------------------------------------------------------------
# Soiling
# --------------------------------------------------------------------------


def test_soiling_accumulates_through_a_dry_spell():
    keep = soiling(np.zeros(10), rate_per_day=0.002)
    assert keep[0] == pytest.approx(1.0 - 0.002)
    assert keep[9] == pytest.approx(1.0 - 0.020)
    assert np.all(np.diff(keep) < 0)


def test_rain_above_the_threshold_cleans_and_below_it_does_not():
    rain = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 9.0, 0.0])
    keep = soiling(rain, rate_per_day=0.01, cleaning_threshold_mm=6.0)
    # 2 mm is not a cleaning event: soiling keeps climbing through day 4.
    assert keep[3] == pytest.approx(1.0 - 0.04)
    # 9 mm clears it completely.
    assert keep[5] == pytest.approx(1.0)
    assert keep[6] == pytest.approx(1.0 - 0.01)


def test_soiling_saturates_at_the_cap():
    keep = soiling(np.zeros(500), rate_per_day=0.002, max_loss=0.08)
    assert keep.min() == pytest.approx(1.0 - 0.08)


def test_a_grace_period_delays_accumulation():
    rain = np.concatenate([[20.0], np.zeros(6)])
    without = soiling(rain, rate_per_day=0.01, grace_days=0)
    with_grace = soiling(rain, rate_per_day=0.01, grace_days=3)
    assert with_grace[-1] > without[-1]
    assert with_grace[1] == pytest.approx(1.0)


def test_soiling_carries_state_in_from_a_previous_run():
    keep = soiling(np.zeros(3), rate_per_day=0.01, initial_loss=0.05)
    assert keep[0] == pytest.approx(0.94)


def test_soiling_in_a_wet_climate_is_small_and_in_a_dry_one_is_not():
    """The property that makes the model worth having over a typed-in number."""
    wet = np.where(np.arange(365) % 4 == 0, 10.0, 0.0)
    dry = np.where(np.arange(365) % 90 == 0, 10.0, 0.0)
    assert np.mean(soiling(wet)) > np.mean(soiling(dry))
    assert 1.0 - np.mean(soiling(dry)) > 0.02


# --------------------------------------------------------------------------
# Snow
# --------------------------------------------------------------------------


def test_snowfall_covers_and_warmth_releases():
    snow = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    warm = np.array([-5.0, -5.0, 2.0, 2.0, 2.0, 2.0])
    keep = snow_cover(snow, warm, tilt_deg=30.0)
    assert keep[0] == 0.0  # fully covered
    assert keep[1] == 0.0  # still frozen
    assert keep[2] > 0.0  # releasing
    assert np.all(np.diff(keep[2:]) >= 0)


def test_snow_stays_while_the_module_is_below_freezing():
    keep = snow_cover(np.array([5.0, 0.0, 0.0]), np.array([-5.0, -5.0, -5.0]))
    assert np.all(keep == 0.0)


def test_a_steeper_array_sheds_faster():
    snow = np.concatenate([[5.0], np.zeros(5)])
    warm = np.full(6, 3.0)
    shallow = snow_cover(snow, warm, tilt_deg=5.0)
    steep = snow_cover(snow, warm, tilt_deg=40.0)
    assert steep[-1] > shallow[-1]


def test_the_substring_penalty_makes_partial_cover_worse_than_its_area():
    """Snow over the bottom cell row takes out a whole substring.

    Linear coverage is the optimistic assumption, and the parameter exists
    so that the optimism is a choice rather than a default nobody saw.
    """
    snow = np.concatenate([[5.0], np.zeros(4)])
    warm = np.full(5, 3.0)
    linear = snow_cover(snow, warm, tilt_deg=30.0, substring_penalty=1.0)
    harsh = snow_cover(snow, warm, tilt_deg=30.0, substring_penalty=2.5)
    assert harsh[-1] < linear[-1]
    assert np.all(harsh >= 0.0)


# --------------------------------------------------------------------------
# Stow, inverter derate, conductor temperature
# --------------------------------------------------------------------------


def test_stow_counts_exactly_the_intervals_above_the_threshold():
    wind = np.array([5.0, 19.9, 20.0, 25.0, 3.0])
    assert list(stow_mask(wind, stow_threshold_ms=20.0)) == [
        False, False, True, True, False
    ]


def test_stow_derate_refuses_to_invent_a_retention():
    """There is no defensible default for what a flat panel receives."""
    wind = np.array([25.0, 5.0])
    with pytest.raises(ValueError, match="no defensible default"):
        stow_derate(wind)

    keep, count = stow_derate(wind, assumed_retention=0.4)
    assert count == 1
    assert keep[0] == pytest.approx(0.4)
    assert keep[1] == pytest.approx(1.0)


def test_stow_derate_from_two_irradiance_series_is_exact():
    wind = np.array([25.0, 25.0, 5.0])
    tracked = np.array([900.0, 600.0, 800.0])
    flat = np.array([450.0, 300.0, 400.0])
    keep, count = stow_derate(wind, poa_tracked=tracked, poa_stowed=flat)
    assert count == 2
    assert keep[0] == pytest.approx(0.5)
    assert keep[2] == pytest.approx(1.0)  # not stowed, so untouched


def test_the_inverter_derate_is_flat_below_the_knee():
    temps = np.array([20.0, 45.0, 50.0, 70.0])
    keep = inverter_ambient_derate(temps, knee_c=45.0, slope_per_k=0.02, floor=0.7)
    assert keep[0] == 1.0 and keep[1] == 1.0
    assert keep[2] == pytest.approx(0.9)
    assert keep[3] == pytest.approx(0.7)  # on the floor


def test_a_buried_conductor_damps_the_air_temperature_swing():
    air = np.array([0.0, 20.0, 40.0])
    buried = conductor_temperature(air, buried=True, damping=0.35, soil_offset_c=4.0)
    assert np.ptp(buried) < np.ptp(air)
    assert np.all(buried > np.mean(air) - np.ptp(air) / 2)
    assert np.allclose(conductor_temperature(air, buried=False), air)


# --------------------------------------------------------------------------
# from_forcing
# --------------------------------------------------------------------------


def test_from_forcing_builds_every_channel_and_names_its_assumptions():
    rain = np.zeros(30)
    rain[10] = 15.0
    forcing = a_forcing(days=30, precipitation=rain)
    derates = from_forcing(forcing, per_day=24, stow_threshold_ms=None)

    assert len(derates) == 30 * 24
    assert np.min(derates.soiling) < 1.0
    assert np.max(derates.soiling) == pytest.approx(1.0)  # the day it rained
    assert np.all(derates.stow == 1.0)  # no trackers to stow
    assert derates.assumed  # the rates are assumptions and say so
    assert "soiling rate" in derates.assumed
    assert derates.conductor_temp_c is not None
    assert "soiling" in derates.summary()


def test_daily_models_are_not_run_on_the_broadcast_series():
    """Running a per-day rate on 24 hourly rows multiplies it by 24."""
    forcing = a_forcing(days=10)
    derates = from_forcing(forcing, per_day=24, stow_threshold_ms=None)
    end_of_day_one = derates.soiling[23]
    assert end_of_day_one == pytest.approx(1.0 - 0.0015)


def test_stow_is_off_for_a_fixed_tilt_array_and_on_when_asked():
    forcing = a_forcing(days=5, wind_speed=np.full(5, 25.0))
    fixed = from_forcing(forcing, per_day=4, stow_threshold_ms=None)
    assert np.all(fixed.stow == 1.0)

    tracked = from_forcing(
        forcing, per_day=4, stow_threshold_ms=20.0, assumed_stow_retention=0.4
    )
    assert np.all(tracked.stow == pytest.approx(0.4))
    assert tracked.events["tracker stow intervals"] == 20


def test_a_derate_outside_the_unit_interval_is_rejected():
    with pytest.raises(ValueError, match="leaves"):
        Derates(
            soiling=np.array([1.1]),
            snow=np.ones(1),
            stow=np.ones(1),
            inverter_ac=np.ones(1),
        )


# --------------------------------------------------------------------------
# Fragility and consequence
# --------------------------------------------------------------------------


def test_an_uncalibrated_curve_refuses_to_produce_a_number():
    """The mistake the module is shaped around: a median of 0.6 against an
    index, which produced $64 bn of capital with no spread in it."""
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s")
    assert curve.median is None
    with pytest.raises(ValueError, match="calibrate"):
        curve.probability(np.array([40.0]))
    with pytest.raises(ValueError, match="uncalibrated"):
        curve.intensity_at(0.1)
    assert "UNCALIBRATED" in curve.describe()


def test_no_shipped_prior_carries_a_median():
    """Shipping one would ship the mistake."""
    assert FRAGILITY_PRIORS
    assert all(c.median is None for c in FRAGILITY_PRIORS)
    assert all(c.intensity for c in FRAGILITY_PRIORS)


def test_calibration_reproduces_the_observed_rate():
    gusts = np.abs(np.linspace(5.0, 45.0, 3650))
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s", beta=0.35)
    fitted = curve.calibrate(gusts, 0.004, years=10.0, source="fleet records")

    assert fitted.median is not None and fitted.median > 0
    modelled = float(np.sum(fitted.probability(gusts))) / 10.0
    assert modelled == pytest.approx(0.004, rel=1e-3)
    assert "fleet records" in fitted.calibrated_to
    assert "median" in fitted.describe()


def test_calibration_demands_a_traceable_source():
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s")
    with pytest.raises(ValueError, match="needs a source"):
        curve.calibrate(np.linspace(1, 40, 100), 0.01, years=1.0, source="")


def test_an_unreachable_rate_is_a_finding_not_an_error():
    """If no median fits, the intensity measure or beta is wrong."""
    # 400 failures a year demanded from 365 days: even a median below every
    # observed gust cannot produce more than one failure per interval.
    gentle = np.full(365, 2.0)
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s")
    with pytest.raises(ValueError, match="failing more often than this peril"):
        curve.calibrate(gentle, 400.0, years=1.0, source="records")


def test_a_curve_cannot_claim_more_precision_than_a_small_fleet_supports():
    with pytest.raises(ValueError, match="claims the failure intensity"):
        Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s", beta=0.05)


def test_probability_rises_with_intensity_and_the_inverse_agrees():
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s", beta=0.4).calibrate(
        np.linspace(5.0, 50.0, 1000), 0.01, years=5.0, source="test"
    )
    probabilities = curve.probability(np.array([10.0, 30.0, 60.0, 90.0]))
    assert np.all(np.diff(probabilities) > 0)
    assert curve.probability(np.array([curve.intensity_at(0.5)]))[0] == pytest.approx(
        0.5, rel=1e-6
    )
    assert curve.intensity_at(0.1) < curve.intensity_at(0.9)


def test_consequence_prices_lost_generation_against_a_simulated_year():
    output = np.concatenate([np.zeros(12), np.full(12, 50e6)] * 10)
    cost = consequence(
        AssetClass.TRANSFORMER,
        Peril.FLOOD,
        output,
        outage_hours=48.0,
        affected_fraction=0.05,
        repair_cost_usd=250_000.0,
        price_usd_per_mwh=40.0,
        start_interval=0,
    )
    assert cost.energy_lost_mwh > 0.0
    assert cost.revenue_lost_usd == pytest.approx(cost.energy_lost_mwh * 40.0)
    assert cost.total_usd == pytest.approx(250_000.0 + cost.revenue_lost_usd)
    assert 0.0 < cost.energy_share_of_total < 1.0


def test_the_same_failure_costs_more_in_summer_than_in_winter():
    """Which is the reason for coupling the hazard model to a plant model.

    A flat availability factor cannot say that a December outage is cheaper
    than a June one; a simulated year can.
    """
    winter = np.full(200, 5e6)
    summer = np.full(200, 60e6)
    output = np.concatenate([winter, summer])
    december = consequence(
        AssetClass.TRANSFORMER, Peril.FLOOD, output, outage_hours=100.0,
        affected_fraction=1.0, repair_cost_usd=0.0, start_interval=0,
        price_usd_per_mwh=30.0,
    )
    june = consequence(
        AssetClass.TRANSFORMER, Peril.FLOOD, output, outage_hours=100.0,
        affected_fraction=1.0, repair_cost_usd=0.0, start_interval=250,
        price_usd_per_mwh=30.0,
    )
    assert june.energy_lost_mwh > 10 * december.energy_lost_mwh


def test_the_rsk_handoff_carries_frequency_severity_and_provenance():
    gusts = np.linspace(5.0, 45.0, 1000)
    curve = Fragility(
        AssetClass.TRACKER, Peril.WIND, "gust, m/s", beta=0.35
    ).calibrate(gusts, 0.002, years=3.0, source="fleet records")
    cost = consequence(
        AssetClass.TRACKER, Peril.WIND, np.full(1000, 40e6), outage_hours=72.0,
        affected_fraction=0.02, repair_cost_usd=40_000.0, price_usd_per_mwh=35.0,
    )
    records = to_rsk_records(
        {(AssetClass.TRACKER, Peril.WIND): curve},
        {Peril.WIND: gusts},
        {(AssetClass.TRACKER, Peril.WIND): cost},
        unit_counts={AssetClass.TRACKER: 1200},
    )
    assert len(records) == 1
    record = records[0]
    assert record["annual_frequency"] == pytest.approx(
        float(np.sum(curve.probability(gusts))) * 1200
    )
    assert record["severity_usd"] == pytest.approx(cost.total_usd)
    assert record["calibrated_to"]
    assert record["median"] is not None


def test_the_handoff_refuses_an_incomplete_exposure():
    curve = Fragility(AssetClass.TRACKER, Peril.WIND, "gust, m/s").calibrate(
        np.linspace(5, 45, 100), 0.01, years=1.0, source="test"
    )
    key = (AssetClass.TRACKER, Peril.WIND)
    with pytest.raises(KeyError, match="no intensity series"):
        to_rsk_records({key: curve}, {}, {}, unit_counts={AssetClass.TRACKER: 10})
    with pytest.raises(KeyError, match="no consequence model"):
        to_rsk_records(
            {key: curve},
            {Peril.WIND: np.linspace(5, 45, 100)},
            {},
            unit_counts={AssetClass.TRACKER: 10},
        )
    with pytest.raises(ValueError, match="no unit count"):
        to_rsk_records(
            {key: curve},
            {Peril.WIND: np.linspace(5, 45, 100)},
            {key: consequence(*key, np.ones(10), outage_hours=1.0,
                              affected_fraction=0.1, repair_cost_usd=1.0)},
            unit_counts={},
        )


# --------------------------------------------------------------------------
# End to end, through the energy model
# --------------------------------------------------------------------------


def _small_plant():
    return reference_plant(
        module=a_module("Aptos Solar Technology LLC DNA-144-BFN10-605W-DG"),
        inverter=a_central_inverter(),
        pad_transformer=TRANSFORMERS["pad-2500-34.5-0.6"],
        gsu=TRANSFORMERS["gsu-20000-115-34.5"],
        string_conductor=CONDUCTORS["2 AWG-cu-0.6kv"],
        combiner_conductor=CONDUCTORS["750-al-0.6kv"],
        lv_conductor=CONDUCTORS["750-al-0.6kv"],
        mv_conductor=CONDUCTORS["1000-al-0.6kv"],
        pads_per_feeder=2,
        feeder_count=1,
    )


def _two_days(poa_peak: float = 1000.0):
    hour = np.arange(48) % 24
    poa = poa_peak * np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0.0, None)
    return Weather(
        poa_global=poa,
        temp_air=20.0 + 10.0 * poa / poa_peak,
        wind_speed=np.full(48, 1.5),
    )


def test_hazard_derates_appear_as_their_own_waterfall_categories():
    weather = _two_days()
    design = _small_plant()
    clean = simulate(design, weather).waterfall

    forcing = a_forcing(days=2, precipitation=np.zeros(2))
    derates = from_forcing(forcing, per_day=24, stow_threshold_ms=None)
    dirty = simulate(design, weather, derates=derates).waterfall

    assert clean.energy_mwh("soiling_w") == 0.0
    assert dirty.energy_mwh("soiling_w") > 0.0
    assert dirty.net_mwh < clean.net_mwh
    assert np.max(np.abs(dirty.residual_w())) < 1e-6
    assert "soiling" in dirty.table()


def test_two_soiling_numbers_are_refused_rather_than_multiplied():
    from plant.electrical import PlantDesign

    design = _small_plant()
    both = PlantDesign(
        name=design.name,
        feeders=design.feeders,
        substation=design.substation,
        soiling_derate=0.97,
    )
    derates = from_forcing(
        a_forcing(days=2), per_day=24, stow_threshold_ms=None
    )
    with pytest.raises(ValueError, match="Two soiling numbers"):
        simulate(both, _two_days(), derates=derates)


def test_snow_takes_the_plant_to_nothing_and_releases_it():
    weather = _two_days()
    snowy = a_forcing(
        days=2,
        precipitation=np.array([20.0, 0.0]),
        mean_temperature=np.array([-4.0, -4.0]),
    )
    derates = from_forcing(snowy, per_day=24, stow_threshold_ms=None)
    assert np.all(derates.snow == 0.0)

    result = simulate(_small_plant(), weather, derates=derates)
    waterfall = result.waterfall
    assert waterfall.energy_mwh("snow_w") > 0.0
    # Covered for the whole window, so nothing survives to the inverters and
    # the plant is a net consumer.
    assert waterfall.net_mwh < 0.0
    assert np.max(np.abs(waterfall.residual_w())) < 1e-6


def test_a_mismatched_derate_length_is_rejected():
    derates = from_forcing(a_forcing(days=5), per_day=24, stow_threshold_ms=None)
    with pytest.raises(ValueError, match="intervals"):
        simulate(_small_plant(), _two_days(), derates=derates)


def test_the_hazard_conductor_temperature_reaches_the_collection_model():
    weather = _two_days()
    design = _small_plant()
    hot = a_forcing(days=2, max_temperature=np.full(2, 45.0))
    cold = a_forcing(days=2, max_temperature=np.full(2, 5.0))

    warm_run = simulate(
        design, weather, derates=from_forcing(hot, per_day=24, stow_threshold_ms=None)
    ).waterfall
    cool_run = simulate(
        design, weather, derates=from_forcing(cold, per_day=24, stow_threshold_ms=None)
    ).waterfall
    assert warm_run.energy_mwh("mv_feeder_w") > cool_run.energy_mwh("mv_feeder_w")


def test_an_ambient_derate_costs_nothing_when_nothing_is_clipping():
    """It lowers the rating, not the power.

    The benchmark finds zero overlap between hot hours and clipping hours at
    a desert site, because the diurnal temperature peak lags solar noon by
    three hours. This is the property that makes that possible: on a plant
    that never reaches its rating, the derate is free however large it is.
    """
    design = _small_plant()
    weak = _two_days(poa_peak=250.0)  # nowhere near the inverter rating
    forcing = a_forcing(days=2, max_temperature=np.full(2, 60.0))
    derates = from_forcing(
        forcing,
        per_day=24,
        temp_air_hourly_c=np.asarray(weak.temp_air),
        stow_threshold_ms=None,
        # Below the 30 C this weather actually reaches, so the derate bites.
        inverter_knee_c=22.0,
        soiling_rate_per_day=0.0,
    )
    assert np.min(derates.inverter_ac) < 1.0  # the derate is real

    hot = simulate(design, weather=weak, derates=derates).waterfall
    assert hot.energy_mwh("inverter_clipping_w") == pytest.approx(0.0, abs=1e-9)

"""The plant electrical network, asserted as conservation and as geometry.

Two kinds of test here. The first kind checks identities that must hold
whatever the numbers are: the loss waterfall closes, real power is conserved
on the feeder, a zero-length conductor costs nothing. Those would survive any
rewrite of the solver and would not survive a mistake in it.

The second kind checks *direction*: longer cable loses more, colder mornings
raise open-circuit voltage, a generation feeder's far end is the high-voltage
end. Those are the ones that catch a sign error, which is the failure mode a
conservation check is blind to — energy balances just as well when it flows
the wrong way.
"""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import a_central_inverter, a_module, an_inverter
from plant.electrical import (
    ArrayBlock,
    Feeder,
    FeederNode,
    FeederSegment,
    PadMount,
    PlantDesign,
    StringDesign,
    Substation,
    Weather,
    check_block,
    reference_plant,
    simulate,
    solve_block,
    solve_feeder,
)
from plant.electrical.dc import block_params, external_resistance_ohm
from plant.electrical.sizing import (
    choose_modules_per_string,
    choose_parallel_sets,
    choose_strings_per_block,
)
from plant.sku.passive import CONDUCTORS, TRANSFORMERS

MODULE = a_module("Aptos Solar Technology LLC DNA-144-BFN10-605W-DG")
INVERTER = a_central_inverter()  # 2.5 MW central, 800-1500 V window

# Three circuits, three voltage classes. The DC side runs to 1,437 V on a
# cold morning so it needs 2 kV PV Wire; the inverter's AC output is a 600 V
# circuit; the collection feeder is 34.5 kV. Using one conductor for all
# three is what the voltage-class checks now refuse, and what this fixture
# did until they were added.
STRING_WIRE = CONDUCTORS["2 AWG-cu-2kv"]
COMBINER_WIRE = CONDUCTORS["750-al-2kv"]
FAT_WIRE = CONDUCTORS["750-al-0.6kv"]
MV_WIRE = CONDUCTORS["1000-al-35kv"]
PAD = TRANSFORMERS["pad-2500-34.5-0.6"]
GSU = TRANSFORMERS["gsu-20000-115-34.5"]


def a_block(*, length_m: float = 80.0, strings: int = 200, modules: int = 25):
    return ArrayBlock(
        string=StringDesign(
            module=MODULE,
            modules_per_string=modules,
            conductor=STRING_WIRE,
            length_m=length_m,
        ),
        strings_per_block=strings,
        inverter=INVERTER,
        combiner_conductor=COMBINER_WIRE,
        combiner_length_m=length_m,
        combiner_parallel_sets=8,
    )


def a_plant(**kwargs) -> PlantDesign:
    return reference_plant(
        module=MODULE,
        inverter=INVERTER,
        pad_transformer=PAD,
        gsu=GSU,
        string_conductor=STRING_WIRE,
        combiner_conductor=COMBINER_WIRE,
        lv_conductor=FAT_WIRE,
        mv_conductor=MV_WIRE,
        pads_per_feeder=kwargs.pop("pads_per_feeder", 3),
        feeder_count=kwargs.pop("feeder_count", 2),
        poi_limit_mw=kwargs.pop("poi_limit_mw", 100.0),
        **kwargs,
    )


def some_weather(n: int = 48) -> Weather:
    """Two days of a crude diurnal cycle. Short, so the tests stay fast."""
    hour = np.arange(n) % 24
    poa = 1000.0 * np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0.0, None)
    return Weather(
        poa_global=poa,
        temp_air=20.0 + 10.0 * poa / 1000.0,
        wind_speed=np.full(n, 1.5),
    )


# --------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------


def test_a_dc_run_is_counted_out_and_back():
    """Loop length, not run length. Halving it halves every DC wiring loss."""
    string = StringDesign(MODULE, 26, STRING_WIRE, length_m=100.0)
    assert string.loop_length_m == 200.0
    assert string.resistance_ohm(75.0) == pytest.approx(
        STRING_WIRE.r_ohm_per_km * 0.2
    )


def test_parallel_sets_divide_the_resistance():
    one = a_block()
    many = ArrayBlock(
        string=one.string,
        strings_per_block=one.strings_per_block,
        inverter=one.inverter,
        combiner_conductor=one.combiner_conductor,
        combiner_length_m=one.combiner_length_m,
        combiner_parallel_sets=4,
    )
    assert many.combiner_resistance_ohm() == pytest.approx(
        one.combiner_resistance_ohm() * one.combiner_parallel_sets / 4
    )
    assert many.combiner_ampacity_a == 4 * COMBINER_WIRE.ampacity_a


def test_a_feeder_must_be_a_tree_with_one_root():
    segment = FeederSegment(MV_WIRE, 100.0)
    with pytest.raises(ValueError, match="roots"):
        Feeder(
            name="two roots",
            nodes=(
                FeederNode("a", None, None),
                FeederNode("b", None, None),
            ),
        )
    with pytest.raises(ValueError, match="not in the feeder"):
        Feeder(
            name="orphan",
            nodes=(
                FeederNode("root", None, None),
                FeederNode("a", "nowhere", segment),
            ),
        )
    with pytest.raises(ValueError, match="cycle"):
        Feeder(
            name="cycle",
            nodes=(
                FeederNode("root", None, None),
                FeederNode("a", "b", segment),
                FeederNode("b", "a", segment),
            ),
        )


def test_a_node_has_a_parent_and_a_segment_or_neither():
    with pytest.raises(ValueError, match="nothing to connect to"):
        FeederNode("a", None, FeederSegment(MV_WIRE, 10.0))
    with pytest.raises(ValueError, match="zero-impedance"):
        FeederNode("a", "root", None)


def test_ordered_puts_parents_before_children():
    segment = FeederSegment(MV_WIRE, 100.0)
    feeder = Feeder(
        name="chain",
        nodes=(
            FeederNode("c", "b", segment),
            FeederNode("a", None, None),
            FeederNode("b", "a", segment),
        ),
    )
    assert [n.name for n in feeder.ordered()] == ["a", "b", "c"]
    assert feeder.route_to_root("c") == ("c", "b", "a")


# --------------------------------------------------------------------------
# The DC side
# --------------------------------------------------------------------------


def test_series_parallel_composition_scales_the_curve():
    """N in series and M in parallel is exact for identical modules.

    So the composite block's maximum power is exactly M·N times one
    module's, with no wiring in the circuit. Anything else means the
    transformation is wrong.
    """
    from plant.convert.single_diode import max_power_point

    block = a_block(length_m=0.0)
    params = block_params(block, 900.0, 35.0, 0.0)
    _, _, composite = max_power_point(params)

    from plant.convert.single_diode import calcparams_cec

    one = calcparams_cec(MODULE, 900.0, 35.0)
    _, _, single = max_power_point(one)

    expected = float(single) * block.strings_per_block * block.string.modules_per_string
    assert float(composite) == pytest.approx(expected, rel=1e-7)


def test_zero_length_wiring_costs_nothing_and_displaces_nothing():
    """The identity that pins the displacement term.

    With no external resistance the array sits exactly at the sum of its
    modules' maxima, so both the resistive loss and the displacement loss
    must be identically zero — not small.
    """
    # Few enough strings that the inverter's current limit does not bite,
    # so the only thing that could separate the two is the wiring.
    block = a_block(length_m=0.0, strings=150)
    solved = solve_block(block, np.array([1000.0]), np.array([45.0]), np.array([30.0]))
    assert solved.current_limit_w.item() == pytest.approx(0.0, abs=1e-6)
    assert solved.wiring_w.item() == 0.0
    assert solved.displacement_w.item() == pytest.approx(0.0, abs=1e-6)
    assert solved.p_dc_w.item() == pytest.approx(solved.ideal_w.item(), rel=1e-9)


def test_the_dc_decomposition_closes_exactly():
    block = a_block()
    weather = some_weather()
    solved = solve_block(
        block, weather.effective_irradiance, weather.temp_cell, weather.temp_air
    )
    assert np.max(np.abs(solved.residual_w())) < 1e-6


def test_longer_cable_loses_more_and_displaces_more():
    """Both terms rise with resistance, and the resistive one dominates."""
    weather = some_weather()
    short = solve_block(
        a_block(length_m=20.0),
        weather.effective_irradiance,
        weather.temp_cell,
        weather.temp_air,
    )
    long = solve_block(
        a_block(length_m=400.0),
        weather.effective_irradiance,
        weather.temp_cell,
        weather.temp_air,
    )
    assert np.sum(long.wiring_w) > np.sum(short.wiring_w)
    assert np.sum(long.displacement_w) >= np.sum(short.displacement_w)
    assert np.sum(long.p_dc_w) < np.sum(short.p_dc_w)
    # The resistive term is first order in R and the displacement term is
    # second order, so the first should dominate at realistic lengths.
    assert np.sum(long.wiring_w) > np.sum(long.displacement_w)


def test_external_resistance_falls_with_more_strings_and_more_sets():
    few = a_block(strings=60)
    many = a_block(strings=240)
    assert external_resistance_ohm(many, 50.0) < external_resistance_ohm(few, 50.0)


def test_conductor_temperature_rises_with_current():
    """The fixed point: more current, hotter copper, more resistance."""
    weather = some_weather()
    solved = solve_block(
        a_block(),
        weather.effective_irradiance,
        weather.temp_cell,
        weather.temp_air,
        thermal_iterations=3,
    )
    sunny = solved.i_dc_a > 0.5 * np.max(solved.i_dc_a)
    assert np.all(solved.conductor_temp_c[sunny] > weather.temp_air[sunny])
    dark = solved.i_dc_a == 0.0
    assert np.allclose(solved.conductor_temp_c[dark], weather.temp_air[dark])


def test_a_short_string_falls_below_the_mppt_floor_and_is_reported():
    """The failure a DC/AC ratio cannot express.

    Six modules in series cannot reach an 800 V MPPT floor at any
    temperature, so the block produces nothing and the whole of its ideal
    output appears in the window category rather than vanishing - and no
    wiring loss is charged, because no current flows.
    """
    block = a_block(modules=6)
    solved = solve_block(block, np.array([1000.0]), np.array([45.0]), np.array([30.0]))
    assert solved.p_dc_w.item() == 0.0
    assert solved.window_w.item() == pytest.approx(solved.ideal_w.item(), rel=1e-9)
    assert solved.wiring_w.item() == 0.0
    assert np.max(np.abs(solved.residual_w())) < 1e-6


def test_a_long_string_trips_the_voltage_ceiling_and_is_flagged_not_derated():
    """Voc above the inverter maximum is a design fault, not a smaller number."""
    block = a_block(modules=40)
    solved = solve_block(block, np.array([1000.0]), np.array([-15.0]), np.array([-15.0]))
    assert bool(solved.hours_over_vdc_max[0]) is True


def test_zero_irradiance_produces_nothing_anywhere():
    solved = solve_block(
        a_block(), np.zeros(5), np.full(5, 10.0), np.full(5, 10.0)
    )
    for name in ("ideal_w", "p_dc_w", "wiring_w", "window_w", "current_limit_w"):
        assert np.all(getattr(solved, name) == 0.0), name


# --------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------


def test_the_chosen_string_passes_the_checks_it_was_chosen_against():
    n = choose_modules_per_string(MODULE, INVERTER)
    m = choose_strings_per_block(MODULE, INVERTER, n, dc_ac_target=1.3)
    report = check_block(a_block(modules=n, strings=m))
    voltage_checks = [c for c in report.checks if c.units == "V"]
    assert all(c.passed for c in voltage_checks), report.report()


def test_one_more_module_breaks_the_cold_voltage_check():
    """The chosen count is the largest that works, so N+1 must fail."""
    n = choose_modules_per_string(MODULE, INVERTER)
    report = check_block(a_block(modules=n + 1))
    cold = next(c for c in report.checks if c.name == "Voc cold vs inverter max")
    # It must fail against the ceiling the chooser actually used, which
    # holds 2% back from the inverter's absolute maximum.
    assert cold.value > INVERTER.vdc_max_v * 0.98


def test_an_impossible_pairing_says_why_rather_than_returning_a_number():
    # A 1020 V MPPT floor against a 1500 V ceiling leaves no room for a
    # modern 50 V module at these temperature extremes. This is a real
    # pairing from the CEC list, not a contrived one.
    narrow = an_inverter("DYNAPOWER COMPANY LLC: CPS-1250 Gen5 {690V}")
    with pytest.raises(ValueError, match="no series count works"):
        choose_modules_per_string(MODULE, narrow)


def test_margins_are_signed_consistently_for_ceilings_and_floors():
    report = check_block(a_block())
    for check in report.checks:
        assert (check.margin >= 0) == check.passed
    assert report.binding in report.checks


def test_parallel_sets_cover_the_code_current():
    sets = choose_parallel_sets(1000.0, FAT_WIRE)
    assert sets * FAT_WIRE.ampacity_a >= 1000.0 * 1.5625
    assert choose_parallel_sets(1.0, FAT_WIRE) == 1


# --------------------------------------------------------------------------
# The collection network
# --------------------------------------------------------------------------


def _two_node_feeder(length_m: float = 1000.0) -> Feeder:
    return Feeder(
        name="one span",
        nodes=(
            FeederNode("bus", None, None),
            FeederNode("pad", "bus", FeederSegment(MV_WIRE, length_m)),
        ),
        nominal_kv=34.5,
    )


def test_a_single_span_matches_the_hand_calculation():
    """Before trusting a sweep on a tree, check it against three lines of algebra.

    One span, one injection, unity power factor. The current is
    ``P / (√3 V)``, the loss is ``3 I² R``, and the voltage rise is
    ``P R / V``. Anything the solver does beyond that on this circuit is
    something it should not be doing.
    """
    feeder = _two_node_feeder(2000.0)
    p = np.array([10e6])
    flow = solve_feeder(feeder, {"pad": p}, conductor_temp_c=50.0)

    r = MV_WIRE.r_at(50.0) * 2.0  # 2 km, per phase
    current = 10e6 / (np.sqrt(3.0) * 34_500.0)
    expected_loss = 3.0 * current**2 * r

    # Within a tenth of a per cent, and the solver is the more correct of
    # the two: the hand calculation divides by nominal voltage, while the
    # solver divides by the risen voltage at the injecting node, which is
    # where the current actually flows.
    assert flow.segments[0].current_a.item() == pytest.approx(current, rel=3e-3)
    assert flow.segments[0].current_a.item() < current
    assert flow.loss_w.item() == pytest.approx(expected_loss, rel=2e-2)
    assert flow.voltage_pu["pad"].item() == pytest.approx(
        1.0 + (10e6 * r) / 34_500.0**2, rel=5e-2
    )


def test_real_power_is_conserved_on_the_feeder():
    feeder = _two_node_feeder()
    p = np.array([0.0, 2e6, 8e6, 20e6])
    flow = solve_feeder(feeder, {"pad": p})
    assert np.allclose(flow.injected_w - flow.delivered_w, flow.loss_w, atol=1e-6)


def test_the_far_end_of_a_generation_feeder_is_the_high_voltage_end():
    """A sign error here balances energy perfectly and is still wrong."""
    segment = FeederSegment(MV_WIRE, 1200.0)
    feeder = Feeder(
        name="chain",
        nodes=(
            FeederNode("bus", None, None),
            FeederNode("near", "bus", segment),
            FeederNode("far", "near", segment),
        ),
    )
    p = np.array([5e6])
    flow = solve_feeder(feeder, {"near": p, "far": p})
    assert flow.voltage_pu["far"].item() > flow.voltage_pu["near"].item() > 1.0
    name, value = flow.worst_node()
    assert name == "far" and value > 1.0


def test_losses_rise_with_the_square_of_power():
    feeder = _two_node_feeder()
    single = solve_feeder(feeder, {"pad": np.array([5e6])})
    double = solve_feeder(feeder, {"pad": np.array([10e6])})
    assert double.loss_w.item() / single.loss_w.item() == pytest.approx(4.0, rel=0.05)


def test_a_worse_power_factor_costs_more_copper_loss():
    """At 0.95 the same real power draws 5% more current and 10.8% more I²R."""
    feeder = _two_node_feeder()
    unity = solve_feeder(feeder, {"pad": np.array([10e6])}, power_factor=1.0)
    lagging = solve_feeder(feeder, {"pad": np.array([10e6])}, power_factor=0.95)
    ratio = lagging.loss_w.item() / unity.loss_w.item()
    assert ratio == pytest.approx(1.0 / 0.95**2, rel=0.02)


def test_absorbing_vars_reduces_the_voltage_rise():
    """Which is what a plant is asked to do when the circuit runs high."""
    feeder = _two_node_feeder(3000.0)
    rising = solve_feeder(feeder, {"pad": np.array([15e6])}, power_factor=1.0)
    helping = solve_feeder(feeder, {"pad": np.array([15e6])}, power_factor=-0.95)
    assert helping.voltage_pu["pad"].item() < rising.voltage_pu["pad"].item()


def test_a_zero_length_span_is_free():
    feeder = _two_node_feeder(0.0)
    flow = solve_feeder(feeder, {"pad": np.array([10e6])})
    assert flow.loss_w.item() == 0.0
    assert flow.voltage_pu["pad"].item() == pytest.approx(1.0)


def test_segment_loading_is_reported_not_enforced():
    """A model that curtails to respect a rating reports a different plant."""
    feeder = _two_node_feeder()
    flow = solve_feeder(feeder, {"pad": np.array([60e6])})
    assert flow.max_loading > 1.0
    assert flow.delivered_w.item() > 0.0


# --------------------------------------------------------------------------
# The whole plant
# --------------------------------------------------------------------------


def test_the_waterfall_closes_over_a_whole_run():
    result = simulate(a_plant(), some_weather())
    assert np.max(np.abs(result.waterfall.residual_w())) < 1e-6
    result.waterfall.check()


def test_every_loss_category_is_non_negative():
    waterfall = simulate(a_plant(), some_weather()).waterfall
    for name in waterfall.categories():
        assert np.min(waterfall.loss_array(name)) >= -1e-9, name


def test_the_plant_exports_negative_power_at_night():
    """Core loss and night tare run in the dark, and derates cannot say so.

    A model built on multiplicative factors can only scale a positive
    number down. This is the hour it gets wrong.
    """
    result = simulate(a_plant(), some_weather())
    dark = np.asarray(some_weather().poa_global) == 0.0
    assert np.all(result.waterfall.net_poi_w[dark] < 0.0)
    assert np.all(result.waterfall.pad_no_load_w[dark] > 0.0)


def test_transformer_core_loss_is_constant_and_winding_loss_is_not():
    waterfall = simulate(a_plant(), some_weather()).waterfall
    assert np.ptp(waterfall.pad_no_load_w) == 0.0
    assert np.ptp(waterfall.pad_load_w) > 0.0


def test_a_tighter_poi_limit_curtails_and_the_losses_fall_with_it():
    """Curtailment is solved for, not clipped off the end.

    When the plant backs down, the current in every conductor upstream
    falls, so the ``I²R`` must fall too. Truncating an unconstrained answer
    at the limit would leave those losses at their full-output values.
    """
    weather = some_weather()
    design = a_plant()
    free = simulate(design, weather)
    peak_mw = float(np.max(free.waterfall.net_poi_w)) / 1e6

    capped = simulate(a_plant(poi_limit_mw=peak_mw * 0.6), weather)
    assert capped.waterfall.energy_mwh("curtailment_w") > 0.0
    assert np.max(capped.waterfall.net_poi_w) <= peak_mw * 0.6 * 1e6 * 1.001
    assert capped.waterfall.energy_mwh("mv_feeder_w") < free.waterfall.energy_mwh(
        "mv_feeder_w"
    )
    assert capped.waterfall.energy_mwh("pad_load_w") < free.waterfall.energy_mwh(
        "pad_load_w"
    )
    # Core loss is not a function of loading, so it must not move.
    assert capped.waterfall.energy_mwh("pad_no_load_w") == pytest.approx(
        free.waterfall.energy_mwh("pad_no_load_w")
    )


def test_assumed_derates_are_reported_as_assumptions():
    weather = some_weather()
    clean = simulate(a_plant(), weather).waterfall
    assert clean.energy_mwh("soiling_w") == 0.0

    design = a_plant()
    dirty = simulate(
        PlantDesign(
            name=design.name,
            feeders=design.feeders,
            substation=design.substation,
            soiling_derate=0.97,
            mismatch_derate=0.98,
        ),
        weather,
    ).waterfall
    assert dirty.energy_mwh("soiling_w") > 0.0
    assert dirty.energy_mwh("mismatch_w") > 0.0
    assert dirty.assumption_share > clean.assumption_share
    assert dirty.net_mwh < clean.net_mwh


def test_more_pad_mounts_for_the_same_capacity_costs_more_core_loss():
    """One inverter per transformer versus two: the trade the waterfall shows."""
    weather = some_weather()
    singles = simulate(a_plant(blocks_per_pad=1, pads_per_feeder=4), weather).waterfall
    doubles = simulate(a_plant(blocks_per_pad=2, pads_per_feeder=2), weather).waterfall
    # Same number of inverters, half the transformers.
    assert doubles.energy_mwh("pad_no_load_w") == pytest.approx(
        singles.energy_mwh("pad_no_load_w") / 2.0
    )


def test_longer_collection_circuits_lose_more():
    weather = some_weather()
    compact = simulate(a_plant(span_length_m=200.0), weather).waterfall
    spread = simulate(a_plant(span_length_m=1200.0), weather).waterfall
    assert spread.energy_mwh("mv_feeder_w") > compact.energy_mwh("mv_feeder_w")
    assert spread.net_mwh < compact.net_mwh


def test_the_performance_ratio_is_measured_against_the_module_maximum():
    result = simulate(a_plant(), some_weather())
    waterfall = result.waterfall
    assert waterfall.performance_ratio == pytest.approx(
        waterfall.net_mwh / waterfall.ideal_mwh
    )
    assert 0.8 < waterfall.performance_ratio < 1.0


def test_the_collection_share_excludes_conversion_and_curtailment():
    waterfall = simulate(a_plant(), some_weather()).waterfall
    assert waterfall.collection_share < waterfall.share("inverter_conversion_w") + 1.0
    components = (
        waterfall.share("lv_cable_w")
        + waterfall.share("pad_no_load_w")
        + waterfall.share("pad_load_w")
        + waterfall.share("mv_feeder_w")
        + waterfall.share("gsu_no_load_w")
        + waterfall.share("gsu_load_w")
    )
    assert waterfall.collection_share == pytest.approx(components)


def test_the_table_and_summary_render():
    result = simulate(a_plant(), some_weather())
    table = result.waterfall.table()
    assert "net at the POI" in table
    assert "Collection system" in table
    summary = result.summary()
    assert "feeder-1" in summary
    assert "MWdc" in summary


def test_identical_pad_mounts_are_not_merged():
    """Frozen dataclasses compare equal, and two transformers are two.

    Keying the per-pad bookkeeping on object equality would silently fold
    every identical pad-mount into one, halving the core loss - and the
    waterfall would still close, which is precisely why this needs its own
    test.
    """
    weather = some_weather()
    two = simulate(a_plant(pads_per_feeder=2, feeder_count=1), weather).waterfall
    four = simulate(a_plant(pads_per_feeder=4, feeder_count=1), weather).waterfall
    assert four.energy_mwh("pad_no_load_w") == pytest.approx(
        2.0 * two.energy_mwh("pad_no_load_w")
    )


def test_a_design_with_no_blocks_is_rejected():
    with pytest.raises(ValueError, match="at least one feeder"):
        PlantDesign(
            name="empty", feeders=(), substation=Substation(gsu=GSU, poi_limit_mw=1.0)
        )
    with pytest.raises(ValueError, match="not a pad-mount"):
        PadMount(transformer=PAD, blocks=(), lv_conductor=FAT_WIRE, lv_length_m=1.0)


def test_weather_rejects_mismatched_series():
    with pytest.raises(ValueError, match="different shapes"):
        Weather(
            poa_global=np.zeros(10), temp_air=np.zeros(9), wind_speed=np.zeros(10)
        )


def test_the_incidence_angle_correction_reduces_the_resource():
    n = 24
    poa = np.full(n, 800.0)
    base = Weather(poa, np.full(n, 25.0), np.full(n, 1.0))
    tilted = Weather(poa, np.full(n, 25.0), np.full(n, 1.0), aoi_deg=np.full(n, 60.0))
    assert np.all(tilted.effective_irradiance < base.effective_irradiance)
    assert np.allclose(base.effective_irradiance, poa)


def test_the_collection_loss_lands_in_a_plausible_band():
    """A coarse guard on the phase 2 gate, runnable without the CEC library.

    ``benchmarks/collection_loss.py`` is the real article: a clear-sky year,
    resolved parts, and a sensitivity sweep, with the result written to
    ``docs/collection-loss.md``. This is the version that runs in a second
    and fails if the network starts producing a number of the wrong order -
    a sign error in the sweep or a missing parallel-set divisor would land
    far outside this band, and both have happened during the build.
    """
    waterfall = simulate(a_plant(pads_per_feeder=8, feeder_count=2), some_weather()).waterfall
    assert 0.002 < waterfall.collection_share < 0.06
    transformers = (
        waterfall.share("pad_no_load_w")
        + waterfall.share("pad_load_w")
        + waterfall.share("gsu_no_load_w")
        + waterfall.share("gsu_load_w")
    )
    # The subtotal is dominated by the transformers on any plausible layout,
    # which is the finding the benchmark reports at length.
    assert transformers > waterfall.share("mv_feeder_w")


def test_a_design_point_subtotal_can_be_lower_than_the_energy_weighted_one():
    """Because core loss is constant, its share is largest at low output.

    The opposite of how an I²R allowance behaves, and the reason a derate
    quoted at the design point has its sign of error backwards here.
    """
    waterfall = simulate(a_plant(), some_weather()).waterfall
    peak = waterfall.peak_mask()
    assert waterfall.collection_share_where(peak) < waterfall.collection_share
    # The I²R terms move the other way, which is what makes the net effect
    # a question about which term dominates rather than an identity.
    assert waterfall.share("mv_feeder_w", peak) > waterfall.share("mv_feeder_w")

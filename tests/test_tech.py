"""The technology layer: conservation, state dependence, and the refusals.

Three kinds of test. The first is energy balance — what comes out, what goes
in and what is lost have to add up for every technology, whatever its physics.
The second is the *direction* of each technology's state dependence, which is
the entire claim of :mod:`plant.tech.storage`: pumped hydro must get better as
it fills and compressed air must get worse, and a model where both went the
same way would be modelling neither.

The third is the control case. `gravity` has to come out flat, because a
method that found every technology state-dependent would be measuring itself
rather than the physics.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.tech import (
    REGISTRY,
    BatteryStore,
    Capability,
    CompressedAir,
    Flywheel,
    GravityStore,
    IronAir,
    LiquidAir,
    PumpedHydro,
    TechKind,
    Terminal,
    ThermalStore,
    build,
    by_capability,
    list_technologies,
)

POWER = 50e6


def every_store():
    """One of each, at its typical duration."""
    for name, spec in REGISTRY.items():
        yield name, build(
            name,
            label=name,
            power_w=POWER,
            energy_wh=POWER * spec.typical_duration_h,
        )


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------


def test_every_registered_technology_builds():
    for name, tech in every_store():
        assert tech.rated_power_w == POWER, name
        assert tech.rated_energy_wh > 0, name
        assert tech.describe(), name


def test_an_unknown_name_lists_the_known_ones():
    with pytest.raises(KeyError, match="Registered:"):
        build("perpetual_motion", label="x", power_w=1.0, energy_wh=1.0)


def test_capability_queries_answer_the_interconnection_question():
    """Which resources are current-limited in a fault, and which are not.

    The single flag that moves a short-circuit screen more than any input,
    so it is a query rather than something inferred from the kind.
    """
    inverter_based = set(by_capability(Capability.INVERTER_BASED))
    synchronous = set(by_capability(Capability.SYNCHRONOUS))
    assert inverter_based and synchronous
    assert inverter_based.isdisjoint(synchronous)
    assert "pumped_hydro" in synchronous
    assert "bess_lfp" in inverter_based
    # Everything that turns a shaft contributes inertia.
    assert synchronous <= set(by_capability(Capability.INERTIA))


def test_only_the_fuel_burning_technology_says_it_burns_fuel():
    burners = set(by_capability(Capability.CONSUMES_FUEL))
    assert burners == {"caes_diabatic"}


def test_listing_filters_by_kind():
    assert set(list_technologies(TechKind.ELECTROCHEMICAL)) == {
        "bess_lfp",
        "bess_nmc",
        "bess_lto",
    }
    assert len(list_technologies()) == len(REGISTRY)


# --------------------------------------------------------------------------
# Energy balance
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_a_cycle_conserves_energy(name: str):
    """Charge, hold, discharge: in minus out minus losses is the state change.

    The identity every technology has to satisfy regardless of what its
    efficiency curve looks like. Checked against the *reservoir*, since
    standing loss never appears at the terminal.
    """
    spec = REGISTRY[name]
    tech = build(
        name, label=name, power_w=POWER, energy_wh=POWER * spec.typical_duration_h
    )
    command = np.concatenate(
        [np.full(6, -0.4 * POWER), np.zeros(4), np.full(6, 0.4 * POWER)]
    )
    result = tech.step(command, state_of_charge_0=0.5, interval_hours=1.0)

    delivered = result.p_terminal_w
    losses = result.total_loss_w()
    soc = result.state["state_of_charge"]

    stored_change = (soc[-1] - 0.5) * tech.rated_energy_wh
    terminal_net = float(np.sum(delivered))  # positive out, negative in
    loss_total = float(np.sum(losses))

    # Energy into the reservoir equals minus the terminal net, less losses.
    assert stored_change == pytest.approx(-terminal_net - loss_total, rel=1e-6, abs=1.0)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_no_technology_returns_more_than_it_took(name: str):
    spec = REGISTRY[name]
    tech = build(
        name, label=name, power_w=POWER, energy_wh=POWER * spec.typical_duration_h
    )
    charge = tech.step(
        np.full(10, -0.5 * POWER), state_of_charge_0=0.2, interval_hours=1.0
    )
    taken = -float(np.sum(charge.p_terminal_w))
    gained = (charge.state["state_of_charge"][-1] - 0.2) * tech.rated_energy_wh
    assert 0.0 < gained < taken


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_losses_are_never_negative(name: str):
    spec = REGISTRY[name]
    tech = build(
        name, label=name, power_w=POWER, energy_wh=POWER * spec.typical_duration_h
    )
    result = tech.step(
        np.array([-POWER, 0.0, POWER, 0.0]), state_of_charge_0=0.5, interval_hours=1.0
    )
    for cause, series in result.losses_w.items():
        assert np.all(series >= -1e-9), cause


def test_the_state_of_charge_floor_reduces_power_rather_than_clipping_energy():
    """Backing out the achievable power is what keeps the balance honest.

    Clipping the energy afterwards would report a power the machine never
    produced, and the conservation test above would still pass.
    """
    tech = build("bess_lfp", label="b", power_w=POWER, energy_wh=POWER)
    result = tech.step(
        np.full(5, POWER), state_of_charge_0=0.20, interval_hours=1.0
    )
    delivered = result.p_terminal_w
    soc = result.state["state_of_charge"]
    assert soc[-1] == pytest.approx(tech.soc_min, abs=1e-6)
    assert delivered[0] > delivered[-1]
    assert delivered[-1] == pytest.approx(0.0, abs=1.0)
    assert np.all(delivered >= -1e-9)


def test_a_full_store_refuses_more_charge():
    tech = build("gravity", label="g", power_w=POWER, energy_wh=POWER)
    result = tech.step(np.full(6, -POWER), state_of_charge_0=0.9, interval_hours=1.0)
    assert result.state["state_of_charge"][-1] <= tech.soc_max + 1e-9
    assert result.p_terminal_w[-1] == pytest.approx(0.0, abs=1.0)


# --------------------------------------------------------------------------
# State dependence: the claim the layer exists to make
# --------------------------------------------------------------------------


def test_pumped_hydro_gets_better_as_it_fills():
    """Head rises, flow falls, and friction goes as flow squared.

    Small for a high-head scheme and the direction is the claim.
    """
    scheme = PumpedHydro(label="ph", power_w=POWER, energy_wh=8 * POWER)
    soc = np.array([0.1, 0.5, 0.9])
    discharging = scheme.efficiency_at(np.full(3, 0.5 * POWER), soc)
    assert np.all(np.diff(discharging) > 0)
    assert np.all(np.diff(scheme.head_m(soc)) > 0)


def test_compressed_air_gets_worse_as_it_fills_in_both_directions():
    """The mirror image of pumped hydro, and the reason one constant cannot
    describe both: compressing into a higher back-pressure costs more, and
    expanding from one throttles away more exergy."""
    cavern = CompressedAir(label="caes", power_w=POWER, energy_wh=10 * POWER)
    soc = np.array([0.1, 0.5, 0.9])
    assert np.all(np.diff(cavern.efficiency_at(np.full(3, 0.5 * POWER), soc)) < 0)
    assert np.all(np.diff(cavern.efficiency_at(np.full(3, -0.5 * POWER), soc)) < 0)
    assert np.all(np.diff(cavern.pressure_bar(soc)) > 0)


def test_a_water_compensated_cavern_holds_pressure_and_loses_the_dependence():
    constant = CompressedAir(
        label="wc", power_w=POWER, energy_wh=10 * POWER, constant_pressure=True
    )
    soc = np.array([0.1, 0.9])
    assert constant.pressure_bar(soc)[0] == constant.pressure_bar(soc)[1]
    efficiency = constant.efficiency_at(np.full(2, 0.5 * POWER), soc)
    assert efficiency[0] == pytest.approx(efficiency[1])


def test_the_two_mechanical_technologies_have_opposite_signs():
    """Stated as one assertion because it is one claim.

    If both moved the same way the model would be describing a shared
    artifact rather than two different machines.
    """
    soc = np.array([0.15, 0.85])
    hydro = PumpedHydro(label="ph", power_w=POWER, energy_wh=8 * POWER)
    cavern = CompressedAir(label="caes", power_w=POWER, energy_wh=10 * POWER)
    hydro_trend = np.diff(hydro.efficiency_at(np.full(2, 0.5 * POWER), soc))[0]
    cavern_trend = np.diff(cavern.efficiency_at(np.full(2, 0.5 * POWER), soc))[0]
    assert hydro_trend > 0 > cavern_trend


def test_iron_air_loses_efficiency_to_hydrogen_evolution_near_full():
    cell = IronAir(label="fe", power_w=POWER, energy_wh=100 * POWER)
    soc = np.array([0.3, 0.7, 0.95])
    charging = cell.efficiency_at(np.full(3, -0.3 * POWER), soc)
    assert charging[0] == pytest.approx(charging[1])  # below the onset
    assert charging[2] < charging[1]  # above it
    # Discharge does not care.
    discharging = cell.efficiency_at(np.full(3, 0.5 * POWER), soc)
    assert np.allclose(discharging, discharging[0])


def test_iron_air_charges_slower_than_it_discharges():
    """The reduction reaction is the rate-limiting one."""
    cell = IronAir(label="fe", power_w=POWER, energy_wh=100 * POWER)
    assert cell.charge_limit_w < cell.rated_power_w
    envelope = cell.envelope(np.array([0.5]))
    assert -envelope.p_min_w[0] < envelope.p_max_w[0]


def test_gravity_is_the_control_case():
    """Flat in state of charge, zero standing loss, and that is the point.

    A method that found every technology state-dependent would be measuring
    itself. This is the row that shows it is not.
    """
    store = GravityStore(label="g", power_w=POWER, energy_wh=4 * POWER)
    soc = np.linspace(0.05, 0.95, 10)
    efficiency = store.efficiency_at(np.full(10, 0.5 * POWER), soc)
    assert np.allclose(efficiency, efficiency[0])
    assert np.all(store.self_discharge_w(soc) == 0.0)
    assert store.linearize().spread == pytest.approx(0.0, abs=1e-9)


def test_a_flywheel_is_ranked_by_standing_loss_not_efficiency():
    """Over a four-hour hold a flywheel gives back less than iron-air at
    half the efficiency. Round-trip efficiency ranks them the wrong way."""
    wheel = Flywheel(label="fw", power_w=POWER, energy_wh=0.25 * POWER)
    cell = IronAir(label="fe", power_w=POWER, energy_wh=100 * POWER)
    assert wheel.linearize().round_trip > cell.linearize().round_trip
    assert (
        wheel.linearize().self_discharge_fraction_per_day
        > 100 * cell.linearize().self_discharge_fraction_per_day
    )


def test_a_warm_battery_is_the_more_efficient_one():
    """Cell resistance falls as temperature rises. The sign surprises people."""
    pack = BatteryStore(label="b", power_w=POWER, energy_wh=4 * POWER)
    soc = np.array([0.5])
    cold = pack.efficiency_at(np.array([POWER]), soc, cell_temperature_c=5.0)
    warm = pack.efficiency_at(np.array([POWER]), soc, cell_temperature_c=40.0)
    assert warm[0] > cold[0]


def test_a_high_rate_chemistry_beats_a_high_energy_one_at_high_rate():
    """Which is why LTO exists, and why a single rate-scaled loss would hide it."""
    rate = 2.0  # 2C
    lto = BatteryStore(label="lto", chemistry="LTO", power_w=POWER, energy_wh=POWER / rate)
    lfp = BatteryStore(label="lfp", chemistry="LFP", power_w=POWER, energy_wh=POWER / rate)
    soc = np.array([0.5])
    assert (
        lto.efficiency_at(np.array([POWER]), soc)[0]
        > lfp.efficiency_at(np.array([POWER]), soc)[0]
    )


def test_a_short_duration_battery_pays_more_standing_loss_proportionally():
    """The auxiliary draw is a function of power and the capacity is not."""
    short = BatteryStore(label="s", power_w=POWER, energy_wh=0.5 * POWER)
    long = BatteryStore(label="l", power_w=POWER, energy_wh=8 * POWER)
    assert (
        short.linearize().self_discharge_fraction_per_day
        > 10 * long.linearize().self_discharge_fraction_per_day
    )


def test_a_thermal_store_round_trip_is_not_a_storage_efficiency():
    """It contains the Rankine efficiency of the power block.

    Carried with a flag so a report can refuse to put it in a table next to
    a battery's.
    """
    store = ThermalStore(label="ts", power_w=POWER, energy_wh=10 * POWER)
    assert store.heat_based is True
    assert store.linearize().round_trip < 0.45
    assert store.efficiency_at(np.array([-0.5 * POWER]), np.array([0.5]))[0] > 0.95


def test_liquid_air_boils_off_and_a_cavern_does_not():
    air = LiquidAir(label="laes", power_w=POWER, energy_wh=8 * POWER)
    cavern = CompressedAir(label="caes", power_w=POWER, energy_wh=10 * POWER)
    soc = np.array([0.8])
    assert air.self_discharge_w(soc)[0] > 10 * cavern.self_discharge_w(soc)[0]


# --------------------------------------------------------------------------
# Linearization, and what it reports
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_linearize_produces_a_usable_triple(name: str):
    spec = REGISTRY[name]
    tech = build(
        name, label=name, power_w=POWER, energy_wh=POWER * spec.typical_duration_h
    )
    linear = tech.linearize()
    assert 0.0 < linear.eta_charge <= 1.0
    assert 0.0 < linear.eta_discharge <= 1.0
    assert linear.round_trip_min <= linear.round_trip_max
    assert linear.spread >= 0.0 and linear.load_spread >= 0.0
    assert linear.worst_spread == max(linear.spread, linear.load_spread)
    assert linear.describe()


def test_the_reported_spread_matches_the_technology_it_came_from():
    """Compressed air's larger spread is across state of charge and pumped
    hydro's is across load. Reporting only one would mis-rank them."""
    cavern = build("caes_diabatic", label="c", power_w=POWER, energy_wh=10 * POWER)
    hydro = build("pumped_hydro", label="h", power_w=POWER, energy_wh=8 * POWER)
    assert cavern.linearize().spread > cavern.linearize().load_spread
    assert hydro.linearize().load_spread > hydro.linearize().spread


def test_the_load_sweep_respects_the_minimum_stable_output():
    """A machine is never asked for less than it can hold.

    Sweeping below it would report a spread the plant can never experience,
    which for pumped hydro roughly doubles the number.
    """
    hydro = PumpedHydro(label="h", power_w=POWER, energy_wh=8 * POWER)
    assert hydro.linearize().operable_from == pytest.approx(0.35)
    flat = GravityStore(label="g", power_w=POWER, energy_wh=4 * POWER)
    assert flat.linearize().operable_from == pytest.approx(0.1)


def test_the_arb_handoff_is_lazy():
    """A technology layer that needed a dispatch optimizer to import would
    be the wrong shape, so the import happens inside the method."""
    import plant.tech.base as base

    source = base.__file__
    with open(source) as handle:
        text = handle.read()
    top = text.split("def to_arb_spec")[0]
    assert "import arb" not in top
    assert "from arb" not in top


# --------------------------------------------------------------------------
# Terminals and identity
# --------------------------------------------------------------------------


def test_every_technology_declares_where_it_measures_power():
    for name, tech in every_store():
        assert isinstance(tech.terminal, Terminal), name


def test_synchronous_machines_report_at_generator_terminals():
    """And inverter-based ones do not, because the difference is a per cent
    and is invisible to any check that does not know which was meant."""
    for name, tech in every_store():
        if Capability.SYNCHRONOUS in tech.capabilities:
            assert tech.terminal is Terminal.AC_GENERATOR, name
        if Capability.INVERTER_BASED in tech.capabilities:
            assert tech.terminal in {Terminal.AC_LV, Terminal.DC}, name


def test_is_inverter_based_is_a_query_not_an_inference():
    """A solar-thermal plant turns a synchronous machine and a PV plant does
    not, despite both being powered by the sun."""
    assert build("bess_lfp", label="b", power_w=1e6, energy_wh=1e6).is_inverter_based()
    assert not build(
        "thermal_store", label="t", power_w=1e6, energy_wh=1e6
    ).is_inverter_based()


def test_duration_classifies_more_usefully_than_efficiency():
    wheel = build("flywheel", label="f", power_w=POWER, energy_wh=0.25 * POWER)
    cell = build("iron_air", label="i", power_w=POWER, energy_wh=100 * POWER)
    assert wheel.duration_h == pytest.approx(0.25)
    assert cell.duration_h == pytest.approx(100.0)


def test_a_degenerate_store_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        GravityStore(label="x", power_w=0.0, energy_wh=1.0)
    with pytest.raises(ValueError, match="state-of-charge window"):
        GravityStore(label="x", power_w=1.0, energy_wh=1.0, soc_min=0.9, soc_max=0.1)


def test_an_unknown_chemistry_lists_the_known_ones():
    with pytest.raises(KeyError, match="known:"):
        BatteryStore(label="x", power_w=1e6, energy_wh=1e6, chemistry="unobtainium")


def test_diabatic_caes_reports_the_fuel_it_burns():
    """Its round-trip efficiency is not comparable with anything else here
    without it, and the honest comparison is against a simple-cycle turbine."""
    cavern = CompressedAir(
        label="caes", power_w=POWER, energy_wh=10 * POWER, diabatic=True
    )
    result = cavern.step(
        np.array([0.0, POWER, POWER]), state_of_charge_0=0.8, interval_hours=1.0
    )
    assert result.fuel_w is not None
    assert result.fuel_w[0] == 0.0  # idle burns nothing
    assert result.fuel_w[1] > 0.0
    assert Capability.CONSUMES_FUEL in cavern.capabilities

    adiabatic = CompressedAir(
        label="acaes", power_w=POWER, energy_wh=10 * POWER, diabatic=False
    )
    assert adiabatic.step(
        np.array([POWER]), state_of_charge_0=0.8, interval_hours=1.0
    ).fuel_w is None
    assert Capability.CONSUMES_FUEL not in adiabatic.capabilities

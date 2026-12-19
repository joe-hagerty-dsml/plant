"""Fault contribution, the screens, and the equipment the requirements imply.

The organising claim of this layer is that a synchronous machine and an
inverter of the same rating are not the same interconnection problem, so most
of these tests are about that difference surviving all the way through: into
the fault number, into which screens pass, and into what ends up on the bill
of materials.

The rest are about refusals. The fault calculation declines to guess for a
technology that declares neither capability, because the two answers differ by
a factor of three to four; and the bill of materials keeps a requirement it
cannot resolve as a flagged line item rather than dropping it, because
dropping it is how an estimate comes out confident and low.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.interconnect import (
    BREAKERS_PER_POSITION,
    BusConfiguration,
    InterconnectionPath,
    Jurisdiction,
    PointOfInterconnection,
    available_fault_current_ka,
    contribution,
    requirements,
    resolve_bill,
    ride_through_category,
    run_screens,
    screen_fault_contribution,
    screen_network_secondary,
    screen_penetration,
    screen_stiffness,
    screen_system_strength,
    screen_transformer_configuration,
    screen_voltage_fluctuation,
    screen_voltage_rise,
    short_circuit_ratio,
)
from plant.interconnect.screens import IEEE1547Category
from plant.sku import SKUClass, default_catalog
from plant.tech import GravityStore, build


def a_poi(**kwargs) -> PointOfInterconnection:
    defaults = {
        "voltage_kv": 34.5,
        "utility_fault_mva": 350.0,
        "x_over_r": 6.0,
        "line_section_peak_mw": 28.0,
        "line_section_minimum_mw": 6.0,
    }
    return PointOfInterconnection(**{**defaults, **kwargs})


def an_inverter_plant(mw: float = 20.0):
    return build("bess_lfp", label="inverter plant", power_w=mw * 1e6, energy_wh=mw * 4e6)


def a_machine_plant(mw: float = 20.0):
    return build("pumped_hydro", label="machine", power_w=mw * 1e6, energy_wh=mw * 8e6)


# --------------------------------------------------------------------------
# Fault contribution
# --------------------------------------------------------------------------


def test_a_machine_contributes_several_times_what_an_inverter_does():
    """The claim the whole technology layer was built to feed.

    Same rating, same voltage, contributions differing by a factor of
    three to four — and almost everything an interconnecting utility cares
    about turns on it.
    """
    inverter = contribution(an_inverter_plant(), voltage_kv=34.5, current_limit_pu=1.2)
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    assert inverter.multiple_of_rated == pytest.approx(1.2)
    assert machine.multiple_of_rated == pytest.approx(1.0 / 0.22, rel=1e-6)
    assert machine.sub_transient_ka > 3.5 * inverter.sub_transient_ka
    assert inverter.rated_current_ka == pytest.approx(machine.rated_current_ka)


def test_an_inverter_contribution_does_not_decay_and_a_machine_does():
    """Which is itself worth seeing in a table: one is a control limit and
    the other is a field that runs down."""
    inverter = contribution(an_inverter_plant(), voltage_kv=34.5)
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    assert inverter.sub_transient_ka == inverter.transient_ka == inverter.steady_ka
    assert machine.sub_transient_ka > machine.transient_ka > machine.steady_ka


def test_the_contribution_can_be_asked_for_at_a_time_not_a_regime():
    """Breaker duty is evaluated at contact parting and relay pickup at
    inception, and a model carrying one number cannot answer both."""
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    assert machine.at_cycles(0.0) == machine.sub_transient_ka
    assert machine.at_cycles(5.0) == machine.transient_ka
    assert machine.at_cycles(60.0) == machine.steady_ka


def test_the_basis_is_recorded_because_the_two_are_different_claims():
    """A current limit is a firmware setting; a reactance is the iron."""
    inverter = contribution(an_inverter_plant(), voltage_kv=34.5)
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    assert inverter.basis == "current_limit"
    assert machine.basis == "sub_transient_reactance"
    assert "control setting" in inverter.source
    assert "property of the machine" in machine.source


def test_a_synchronous_machine_without_a_reactance_is_refused():
    """There is no default for the number the screen turns on."""
    with pytest.raises(ValueError, match='X"d'):
        contribution(a_machine_plant(), voltage_kv=34.5)


def test_a_technology_that_declares_neither_capability_is_refused():
    """The two answers differ by a factor of three to four, so there is no
    defensible default between them."""

    class Mystery(GravityStore):
        @property
        def capabilities(self):
            return frozenset()

    unknown = Mystery(label="?", power_w=10e6, energy_wh=40e6)
    with pytest.raises(ValueError, match="neither INVERTER_BASED nor SYNCHRONOUS"):
        contribution(unknown, voltage_kv=34.5)


def test_a_resource_cannot_be_both_at_one_terminal():
    class Both(GravityStore):
        @property
        def capabilities(self):
            from plant.tech import Capability

            return frozenset({Capability.INVERTER_BASED, Capability.SYNCHRONOUS})

    with pytest.raises(ValueError, match="both INVERTER_BASED and SYNCHRONOUS"):
        contribution(Both(label="x", power_w=1e6, energy_wh=1e6), voltage_kv=34.5)


def test_the_source_impedance_splits_into_r_and_x_by_the_x_over_r():
    """Using the magnitude as if it were pure reactance understates the
    resistance that damps the asymmetry."""
    poi = a_poi(x_over_r=6.0)
    z = poi.source_impedance_ohm
    assert abs(z) == pytest.approx(poi.voltage_kv**2 / poi.utility_fault_mva)
    assert z.imag / z.real == pytest.approx(6.0, rel=1e-6)
    assert z.real > 0


def test_a_stiffer_bus_has_a_higher_asymmetry_factor():
    """Which is why momentary duty is checked separately from interrupting.

    The factor is the peak instantaneous current as a multiple of the
    symmetrical RMS value, so it exceeds root two by construction. At a
    transmission X/R it approaches 2.6 — which is exactly the ratio the
    shipped breakers use between their close-and-latch and interrupting
    ratings, so the two halves of the model agree without having been made
    to.
    """
    soft = a_poi(x_over_r=3.0).asymmetry_factor
    stiff = a_poi(x_over_r=25.0).asymmetry_factor
    assert np.sqrt(2.0) < soft < stiff < 2.8

    catalog = default_catalog()
    breaker = catalog.get(SKUClass.BREAKER, "brk-245kv-3000a-50ka")
    ratio = breaker.close_latch_ka / breaker.interrupting_ka
    assert stiff == pytest.approx(ratio, rel=0.05)


def test_fault_currents_add_arithmetically_which_is_the_conservative_choice():
    poi = a_poi()
    one = contribution(an_inverter_plant(10.0), voltage_kv=34.5)
    total = available_fault_current_ka(poi, [one, one])
    assert total == pytest.approx(poi.utility_fault_ka + 2 * one.sub_transient_ka)


# --------------------------------------------------------------------------
# The screens
# --------------------------------------------------------------------------


def test_the_same_megawatts_pass_or_fail_depending_what_makes_them():
    """The clearest statement of why technology is not a detail.

    Twenty megawatts of inverter passes the fault screen on this circuit and
    twenty megawatts of synchronous machine does not.
    """
    poi = a_poi()
    inverter = contribution(an_inverter_plant(), voltage_kv=34.5)
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    assert screen_fault_contribution(poi, [inverter]).passed
    assert not screen_fault_contribution(poi, [machine]).passed


def test_every_screen_reports_a_margin_not_a_verdict():
    poi = a_poi()
    result = run_screens(poi, 2.0, [contribution(an_inverter_plant(2.0), voltage_kv=34.5)])
    for check in result.checks:
        assert np.isfinite(check.margin) or np.isinf(check.margin)
        assert check.why
        assert (check.margin >= 0) == check.passed


def test_the_penetration_screen_needs_the_load_it_tests_against():
    """Reported as not run rather than passed, because a screen with no
    threshold is not a screen."""
    with pytest.raises(ValueError, match="line section peak load"):
        screen_penetration(a_poi(line_section_peak_mw=0.0), 5.0)


def test_existing_generation_counts_toward_the_penetration_screen():
    poi_empty = a_poi(existing_generation_mw=0.0)
    poi_busy = a_poi(existing_generation_mw=3.0)
    assert screen_penetration(poi_empty, 3.0).passed
    assert not screen_penetration(poi_busy, 3.0).passed


def test_the_voltage_rise_screen_binds_at_minimum_load_not_peak():
    """Which is exactly the case the penetration screen does not look at."""
    # Both minimum loads below the plant's output, so both cases are net
    # export and the comparison is of rise against rise. Above it the circuit
    # is importing and the same screen is reporting a voltage *drop*, which
    # is a different question wearing the same name.
    quiet = a_poi(line_section_minimum_mw=0.5)
    busier = a_poi(line_section_minimum_mw=8.0)
    assert screen_voltage_rise(quiet, 10.0).value > screen_voltage_rise(
        busier, 10.0
    ).value


def test_absorbing_vars_reduces_the_voltage_rise_and_costs_energy_elsewhere():
    """The remedy a utility asks for, and the reason it is not free: the extra
    current shows up as I2R in plant.electrical."""
    poi = a_poi(line_section_minimum_mw=0.0)
    unity = screen_voltage_rise(poi, 10.0, power_factor=1.0)
    absorbing = screen_voltage_rise(poi, 10.0, power_factor=-0.95)
    assert absorbing.value < unity.value


def test_the_voltage_step_is_the_ratio_of_plant_to_fault_duty():
    """A first-order identity worth pinning: ΔV/V ≈ S_plant / S_fault."""
    poi = a_poi(utility_fault_mva=350.0)
    step = screen_voltage_fluctuation(poi, 20.0)
    assert step.value == pytest.approx(20.0 / 350.0, rel=1e-6)


def test_the_grounding_screen_is_a_consequence_not_a_margin():
    """An ungrounded source on a grounded circuit puts 1.73 pu on the
    unfaulted phases against insulation rated for about 1.25."""
    grounded_circuit = a_poi(effectively_grounded=True)
    bad = screen_transformer_configuration(
        grounded_circuit, plant_winding_grounded=False
    )
    good = screen_transformer_configuration(
        grounded_circuit, plant_winding_grounded=True
    )
    assert not bad.passed
    assert bad.value == pytest.approx(np.sqrt(3.0))
    assert good.passed and good.value == 1.0
    # On an already-ungrounded circuit the mechanism does not exist.
    assert screen_transformer_configuration(
        a_poi(effectively_grounded=False), plant_winding_grounded=False
    ).passed


def test_a_network_secondary_fails_outright_and_reads_as_plus_or_minus_100():
    radial = screen_network_secondary(a_poi(network_type="radial"))
    network = screen_network_secondary(a_poi(network_type="spot_network"))
    assert radial.passed and not network.passed
    # A boolean dressed as a margin, rather than a division by a zero limit.
    assert radial.margin == pytest.approx(1.0)
    assert network.margin == pytest.approx(-1.0)


def test_system_strength_applies_to_inverters_and_not_to_machines():
    """A synchronous machine contributes to the strength being measured, so
    an SCR of 1.5 is a different situation for it than for a PV plant."""
    poi = a_poi(utility_fault_mva=40.0)
    assert short_circuit_ratio(poi, 20.0) == pytest.approx(2.0)
    assert not screen_system_strength(poi, 20.0, inverter_based=True).passed
    machine = screen_system_strength(poi, 20.0, inverter_based=False)
    assert machine.passed
    assert "not applicable" in machine.why


def test_the_stiffness_screen_is_the_reciprocal_view_of_the_fault_screen():
    poi = a_poi()
    inverter = contribution(an_inverter_plant(), voltage_kv=34.5)
    stiffness = screen_stiffness(poi, [inverter])
    assert stiffness.value == pytest.approx(
        poi.utility_fault_ka / inverter.sub_transient_ka
    )
    assert stiffness.passed


def test_running_the_screens_reports_every_failure_not_just_the_first():
    """A plant failing only penetration is resized; one failing three is at
    the wrong point on the system."""
    poi = a_poi(utility_fault_mva=40.0, network_type="spot_network")
    machine = contribution(
        a_machine_plant(), voltage_kv=34.5, sub_transient_reactance_pu=0.22
    )
    result = run_screens(
        poi, 20.0, [machine], inverter_based=False, plant_winding_grounded=False
    )
    names = {c.name for c in result.failures()}
    assert len(names) >= 3
    assert "network secondary" in names
    assert not result.passed
    assert "would be required" in result.report()


def test_the_jurisdiction_is_recorded_because_the_answer_depends_on_it():
    poi = a_poi()
    contributions = [contribution(an_inverter_plant(2.0), voltage_kv=34.5)]
    for jurisdiction in Jurisdiction:
        result = run_screens(poi, 2.0, contributions, jurisdiction=jurisdiction)
        assert result.jurisdiction is jurisdiction
        assert str(jurisdiction) in result.report()


def test_a_missing_minimum_load_is_noted_rather_than_assumed_away():
    poi = a_poi(line_section_minimum_mw=0.0)
    result = run_screens(
        poi, 2.0, [contribution(an_inverter_plant(2.0), voltage_kv=34.5)]
    )
    assert any("minimum line-section load" in note for note in result.notes)


def test_the_two_1547_category_systems_are_separate():
    """A utility asking for "Category II" has said nothing about the
    reactive requirement, and conflating the two is common."""
    assert ride_through_category(
        bulk_system_relevant=True, penetration_fraction=0.01
    ) is IEEE1547Category.RIDE_THROUGH_III
    assert ride_through_category(
        bulk_system_relevant=False, penetration_fraction=0.2
    ) is IEEE1547Category.RIDE_THROUGH_II
    assert ride_through_category(
        bulk_system_relevant=False, penetration_fraction=0.02
    ) is IEEE1547Category.RIDE_THROUGH_I
    # The regulation categories are a different axis entirely.
    assert IEEE1547Category.REGULATION_A not in {
        IEEE1547Category.RIDE_THROUGH_I,
        IEEE1547Category.RIDE_THROUGH_II,
        IEEE1547Category.RIDE_THROUGH_III,
    }


# --------------------------------------------------------------------------
# The equipment the requirements imply
# --------------------------------------------------------------------------


def a_transmission_poi() -> PointOfInterconnection:
    return PointOfInterconnection(
        voltage_kv=230.0,
        utility_fault_mva=6000.0,
        x_over_r=18.0,
        line_section_peak_mw=2000.0,
        line_section_minimum_mw=600.0,
    )


def a_bill(path: InterconnectionPath, **kwargs):
    poi = kwargs.pop("poi", a_transmission_poi())
    plant_mw = kwargs.pop("plant_mw", 100.0)
    reqs = requirements(path, plant_mw=plant_mw, poi=poi, **kwargs)
    return resolve_bill(
        path,
        reqs,
        default_catalog(),
        plant_mw=plant_mw,
        voltage_kv=poi.voltage_kv,
    )


def test_the_three_paths_are_different_projects_not_different_sizes():
    direct = a_bill(InterconnectionPath.DIRECT)
    distribution = a_bill(InterconnectionPath.DISTRIBUTION)
    transmission = a_bill(InterconnectionPath.TRANSMISSION)
    assert (
        direct.total_cost_usd < distribution.total_cost_usd < transmission.total_cost_usd
    )
    assert len(direct.items) < len(transmission.items)


def test_a_direct_connection_needs_no_settlement_metering():
    """The energy never crosses a settlement boundary."""
    direct = a_bill(InterconnectionPath.DIRECT)
    assert not any("revenue metering" in i.requirement.item for i in direct.items)
    distribution = a_bill(InterconnectionPath.DISTRIBUTION)
    assert any("revenue metering" in i.requirement.item for i in distribution.items)


def test_the_breaker_count_follows_the_bus_configuration_not_the_plant():
    """The largest equipment decision on a transmission interconnection, and
    the one least related to the plant."""
    counts = {}
    for configuration in BusConfiguration:
        bill = a_bill(
            InterconnectionPath.TRANSMISSION,
            bus_configuration=configuration,
            circuits=2,
        )
        item = next(i for i in bill.items if "breaker positions" in i.requirement.item)
        counts[configuration] = item.requirement.quantity
    assert counts[BusConfiguration.RING_BUS] == 2.0
    assert counts[BusConfiguration.BREAKER_AND_A_HALF] == 3.0
    assert counts[BusConfiguration.DOUBLE_BREAKER] == 4.0
    assert all(
        counts[c] == BREAKERS_PER_POSITION[c] * 2 for c in BusConfiguration
    )


def test_transmission_protection_is_redundant_by_default_and_others_are_not():
    transmission = a_bill(InterconnectionPath.TRANSMISSION)
    distribution = a_bill(InterconnectionPath.DISTRIBUTION)
    relays = {
        "transmission": next(
            i.requirement.quantity
            for i in transmission.items
            if "interconnection relay" in i.requirement.item
        ),
        "distribution": next(
            i.requirement.quantity
            for i in distribution.items
            if "interconnection relay" in i.requirement.item
        ),
    }
    assert relays["transmission"] == 2.0
    assert relays["distribution"] == 1.0


def test_a_failed_screen_buys_equipment_and_names_the_screen():
    """The mechanism the module exists to express."""
    poi = a_transmission_poi()
    screens = run_screens(
        poi, 100.0, [contribution(an_inverter_plant(100.0), voltage_kv=230.0)],
        plant_winding_grounded=False,
    )
    assert "transformer grounding" in {c.name for c in screens.failures()}

    bill = a_bill(InterconnectionPath.TRANSMISSION, screens=screens.checks)
    grounding = [i for i in bill.items if "grounding transformer" in i.requirement.item]
    assert len(grounding) == 1
    assert "FAILED transformer grounding" in grounding[0].requirement.driver

    clean = a_bill(InterconnectionPath.TRANSMISSION)
    assert not any("grounding transformer" in i.requirement.item for i in clean.items)


def test_a_weak_grid_buys_a_synchronous_condenser_and_it_is_flagged_conditional():
    weak = PointOfInterconnection(
        voltage_kv=230.0,
        utility_fault_mva=150.0,
        line_section_peak_mw=2000.0,
        line_section_minimum_mw=600.0,
    )
    screens = run_screens(
        weak, 100.0, [contribution(an_inverter_plant(100.0), voltage_kv=230.0)],
        inverter_based=True,
    )
    assert "system strength (SCR)" in {c.name for c in screens.failures()}
    bill = a_bill(
        InterconnectionPath.TRANSMISSION, poi=weak, screens=screens.checks
    )
    condenser = next(
        i for i in bill.items if "synchronous condenser" in i.requirement.item
    )
    assert condenser.requirement.optional
    assert bill.conditional_cost_usd >= condenser.total_cost_usd
    assert "conditional on" in " ".join(bill.caveats())


def test_undemonstrable_anti_islanding_buys_transfer_trip():
    """Frequently the largest single item on a distribution interconnection."""
    with_dtt = a_bill(
        InterconnectionPath.DISTRIBUTION, anti_islanding_demonstrable=False
    )
    without = a_bill(InterconnectionPath.DISTRIBUTION)
    assert any("transfer trip" in i.requirement.item for i in with_dtt.items)
    assert not any("transfer trip" in i.requirement.item for i in without.items)
    assert with_dtt.total_cost_usd > without.total_cost_usd


def test_the_step_up_is_sized_against_its_forced_cooling_rating():
    """A 100/133 MVA unit carries 133 with its fans on, and sizing against
    the ONAN rating alone rejects the unit the industry would use."""
    bill = a_bill(InterconnectionPath.TRANSMISSION, plant_mw=100.0)
    step_up = next(i for i in bill.items if "step-up" in i.requirement.item)
    assert step_up.sku is not None
    assert step_up.sku.kva_forced >= 100.0 * 1000.0 / 0.95
    assert step_up.sku.kva < 100.0 * 1000.0 / 0.95  # the ONAN rating alone would fail
    assert step_up.unit_cost_usd > 0


def test_the_schedule_is_set_by_lead_time_and_not_by_cost():
    """For the high-voltage items the lead time is the binding constraint,
    and missing an in-service date usually means losing a queue position."""
    bill = a_bill(InterconnectionPath.TRANSMISSION)
    longest = bill.longest_lead
    assert longest is not None
    assert longest.lead_time_weeks >= 100

    # On this bill the step-up happens to be both the costliest and the
    # slowest. The claim is not that they are different items but that they
    # are different *orderings*: ranking the bill by money and by weeks gives
    # different lists, so a report that gives only one is answering half the
    # question.
    by_cost = [i.requirement.item for i in sorted(
        bill.items, key=lambda i: -i.total_cost_usd
    )]
    by_lead = [i.requirement.item for i in sorted(
        bill.items, key=lambda i: -i.lead_time_weeks
    )]
    assert by_cost != by_lead


def test_an_unresolvable_requirement_is_kept_and_flagged_not_dropped():
    """Dropping it is how a bill of materials comes out confident and low."""
    tiny = PointOfInterconnection(
        voltage_kv=765.0,  # nothing in the catalogue is rated for it
        utility_fault_mva=20_000.0,
        line_section_peak_mw=5000.0,
    )
    bill = a_bill(InterconnectionPath.TRANSMISSION, poi=tiny, plant_mw=500.0)
    unpriced = bill.unpriced_items
    assert unpriced
    assert any("no part in the catalog" in i.note for i in unpriced)
    assert any("placeholders" in c for c in bill.caveats())


def test_every_line_item_records_what_required_it():
    for path in InterconnectionPath:
        bill = a_bill(path)
        for item in bill.items:
            assert len(item.requirement.driver) > 20, (path, item.requirement.item)
        assert bill.report()


def test_the_bill_prices_a_transformer_on_its_own_rating_not_the_plants():
    """Pricing a 100 MVA unit per kVA against the plant rating would be a
    coincidence here and wrong in general."""
    catalog = default_catalog()
    transformer = catalog.get(SKUClass.TRANSFORMER, "gsu-100000-230-34.5")
    assert transformer.cost is not None
    bill = a_bill(InterconnectionPath.TRANSMISSION, plant_mw=100.0)
    step_up = next(i for i in bill.items if "step-up" in i.requirement.item)
    assert step_up.unit_cost_usd == pytest.approx(
        transformer.cost.amount * transformer.kva
    )

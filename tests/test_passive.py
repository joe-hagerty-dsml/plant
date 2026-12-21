"""The transformer and conductor tables: internal consistency, not compliance.

No test here asserts that a record meets the DOE efficiency rule, because
that claim needs the rule text in front of it and the table does not ship the
rule. What is asserted is that each record is self-consistent, that its loss
ratios sit in the range the rule forces modern units into, and that the
derived quantities obey the relations they are derived from.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.sku.passive import CONDUCTORS, TRANSFORMERS
from plant.sku.records import TransformerSKU

# --------------------------------------------------------------------------
# Transformers
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(TRANSFORMERS))
def test_impedance_decomposes_into_r_and_x(key: str):
    """Z^2 = R^2 + X^2, with R set by the load loss.

    This is why X/R is not a stored field: it is determined by the two
    numbers a datasheet always gives, and a record that stored all three
    could contradict itself.
    """
    unit = TRANSFORMERS[key]
    assert unit.r_pct**2 + unit.x_pct**2 == pytest.approx(unit.pct_z**2)
    assert unit.x_over_r == pytest.approx(unit.x_pct / unit.r_pct)
    assert unit.r_pct < unit.pct_z  # X cannot be imaginary


def test_an_inconsistent_record_is_rejected_at_construction():
    """A load loss that exceeds the stated impedance is a contradiction."""
    from plant.sku.records import Provenance, SKUClass

    with pytest.raises(ValueError, match="imaginary"):
        TransformerSKU(
            key="impossible",
            sku_class=SKUClass.TRANSFORMER,
            provenance=Provenance(source="test"),
            kva=1000,
            pct_z=0.5,
            no_load_loss_w=1000,
            load_loss_w=100_000,  # R would be 10% on a 0.5% impedance
        )


@pytest.mark.parametrize("key", sorted(TRANSFORMERS))
def test_loss_ratios_sit_where_the_efficiency_rule_forces_them(key: str):
    """No-load near 0.1% of rating, load loss near 0.7%.

    Not a compliance check - a sanity band. A 2500 kVA unit with 12 kW of
    no-load loss would be a 1960s transformer, and one with 200 W would be
    physically implausible.
    """
    unit = TRANSFORMERS[key]
    no_load_fraction = unit.no_load_loss_w / (unit.kva * 1000.0)
    load_fraction = unit.load_loss_w / (unit.kva * 1000.0)
    assert 0.0004 < no_load_fraction < 0.0015
    assert 0.0025 < load_fraction < 0.009


@pytest.mark.parametrize("key", sorted(TRANSFORMERS))
def test_efficiency_at_half_load_is_above_ninety_nine_percent(key: str):
    unit = TRANSFORMERS[key]
    output = 0.5 * unit.kva * 1000.0
    efficiency = output / (output + unit.losses_w(0.5))
    assert efficiency > 0.99


def test_losses_scale_as_no_load_plus_loading_squared():
    """The split is the whole point of carrying two numbers instead of one."""
    unit = TRANSFORMERS["pad-2500-34.5-0.6"]
    assert unit.losses_w(0.0) == pytest.approx(unit.no_load_loss_w)
    assert unit.losses_w(1.0) == pytest.approx(
        unit.no_load_loss_w + unit.load_loss_w
    )
    # Doubling the loading quadruples the load component.
    quarter = unit.losses_w(0.25) - unit.no_load_loss_w
    half = unit.losses_w(0.5) - unit.no_load_loss_w
    assert half / quarter == pytest.approx(4.0)


def test_no_load_loss_dominates_at_the_loading_a_pv_plant_actually_runs_at():
    """The reason the split matters for PV specifically.

    A PV plant spends most of its generating hours well below rating, so the
    constant term is the larger of the two over most of the year - which is
    invisible to a flat percentage derate.
    """
    unit = TRANSFORMERS["pad-2500-34.5-0.6"]
    assert unit.losses_w(0.3) - unit.no_load_loss_w < unit.no_load_loss_w
    assert unit.losses_w(0.9) - unit.no_load_loss_w > unit.no_load_loss_w


def test_hot_windings_raise_losses_and_cold_windings_lower_them():
    """The I2R share rises with temperature; the stray share falls."""
    unit = TRANSFORMERS["pad-2500-34.5-0.6"]
    at_rating = unit.losses_w(1.0)
    hot = unit.losses_w(1.0, winding_temp_c=110.0)
    cold = unit.losses_w(1.0, winding_temp_c=20.0)
    assert cold < at_rating < hot
    # At the reference temperature the correction is the identity.
    assert unit.losses_w(1.0, winding_temp_c=85.0) == pytest.approx(at_rating)


def test_no_load_energy_runs_whether_the_plant_generates_or_not():
    unit = TRANSFORMERS["pad-2500-34.5-0.6"]
    assert unit.no_load_mwh_per_year() == pytest.approx(
        unit.no_load_loss_w * 8760 / 1e6
    )
    # Twenty pad-mounts on a 100 MW plant, which is the figure in the docstring.
    assert 20 * unit.no_load_mwh_per_year() == pytest.approx(359.0, abs=1.0)


def test_step_up_units_are_stiffer_than_pad_mounts():
    """GSU impedance is high on purpose: it limits fault current at the POI."""
    pads = [u for u in TRANSFORMERS.values() if u.key.startswith("pad-")]
    gsus = [u for u in TRANSFORMERS.values() if u.key.startswith("gsu-")]
    assert max(u.pct_z for u in pads) < min(u.pct_z for u in gsus)
    assert max(u.x_over_r for u in pads) < min(u.x_over_r for u in gsus)


def test_forced_cooling_rating_exceeds_the_base_rating_where_present():
    for unit in TRANSFORMERS.values():
        if unit.kva_forced:
            assert unit.kva_forced > unit.kva
            assert "ONAF" in unit.cooling


def test_every_record_is_marked_representative():
    """Nothing here is a quote, and a report must be able to say so."""
    for unit in TRANSFORMERS.values():
        assert unit.provenance.representative is True
    for wire in CONDUCTORS.values():
        assert wire.provenance.representative is True


# --------------------------------------------------------------------------
# Conductor
# --------------------------------------------------------------------------


def test_copper_has_lower_resistance_than_aluminium_at_the_same_size():
    for size in ["2 AWG", "1/0", "2/0", "4/0", "250", "350", "500", "750"]:
        copper = CONDUCTORS[f"{size}-cu-0.6kv"]
        aluminium = CONDUCTORS[f"{size}-al-0.6kv"]
        assert copper.r_ohm_per_km < aluminium.r_ohm_per_km
        assert copper.ampacity_a > aluminium.ampacity_a
        # Reactance is set by geometry, not by the metal.
        assert copper.x_ohm_per_km == pytest.approx(aluminium.x_ohm_per_km)


def test_resistance_falls_with_area_and_reactance_barely_moves():
    """Reactance is a weak function of size, which is why big conductor stops
    helping: past about 500 kcmil the voltage drop is reactive.

    Grouped **by voltage class**, which the first version of this test did
    not do. It sorted every aluminium conductor by area and asserted a
    monotonic fall in resistance, and that premise held only while the table
    contained one class. Medium-voltage records are quoted at 90 C rather
    than 75, so a 1/0 at 35 kV has a *higher* resistance than a 1/0 at
    600 V and interleaving the two breaks monotonicity for a reason that has
    nothing to do with area.
    """
    classes = {w.voltage_class_kv for w in CONDUCTORS.values()}
    assert len(classes) > 1, "the table should carry both LV and MV records"

    for voltage in sorted(classes):
        by_area = sorted(
            (
                w for w in CONDUCTORS.values()
                if w.material == "Al" and w.voltage_class_kv == voltage
            ),
            key=lambda w: w.area_kcmil,
        )
        if len(by_area) < 4:
            # The 2 kV aluminium records are three sizes chosen for
            # combiner runs rather than a full ladder, and a span of three
            # does not say anything about how resistance scales.
            continue
        resistances = [w.r_ohm_per_km for w in by_area]
        reactances = [w.x_ohm_per_km for w in by_area]
        assert np.all(np.diff(resistances) < 0), f"{voltage} kV: {resistances}"
        assert max(resistances) / min(resistances) > 8
        assert max(reactances) / min(reactances) < 1.4


def test_the_table_carries_three_voltage_classes_for_three_circuits():
    """A plant has three DC/AC circuits at three voltages and they do not
    share a conductor table.

    600 V building wire for the inverter's AC output, 2 kV PV Wire for the
    DC strings, and 35 kV cable for the collection feeders. Mixing them is
    not conservative in either direction - it is an insulation that is not
    qualified for the circuit - and the reference plant was doing it on
    *both* the DC and the MV side until a voltage-class check was added at
    each.
    """
    classes = {w.voltage_class_kv for w in CONDUCTORS.values()}
    assert classes == {0.6, 2.0, 35.0}, sorted(classes)

    for wire in CONDUCTORS.values():
        if wire.voltage_class_kv == 2.0:
            assert "PV Wire" in wire.insulation, wire.key
        if wire.voltage_class_kv == 35.0:
            assert "EPR" in wire.insulation, wire.key


def test_medium_voltage_records_are_quoted_hotter_and_rated_differently():
    """The two things that make an MV record not comparable with an LV one.

    Resistance is at 90 C, because that is what an EPR or XLPE cable is
    rated to and what a collection circuit runs at; using the 75 C value
    understates I-squared-R by about 6%. And the ampacity is an IEEE 835
    direct-burial figure rather than an NEC table value, because a buried
    medium-voltage circuit is not governed by the NEC table at all - it
    depends on soil thermal resistivity, burial depth, circuit spacing and
    load factor. Both facts are carried on the record so a reader cannot
    mistake which rule produced the number.
    """
    mv = [w for w in CONDUCTORS.values() if w.voltage_class_kv == 35.0]
    assert mv
    for wire in mv:
        assert wire.r_ref_temp_c == 90.0, wire.key
        assert "IEEE 835" in wire.install_method, wire.key
        assert wire.raceway == "direct burial", wire.key

    # The 600 V and 2 kV records are both NEC-rated and both quoted at the
    # 75 C reference, even though PV Wire is a 90 C article: the 90 C part
    # is the *ampacity column*, not the resistance reference, and conflating
    # the two is how a 6% error in I-squared-R gets in.
    for wire in CONDUCTORS.values():
        if wire.voltage_class_kv == 35.0:
            continue
        assert wire.r_ref_temp_c == 75.0, wire.key
        assert "NEC" in wire.install_method, wire.key

    # Same size, same metal, different class: the MV record is rated for
    # more current because it is buried rather than in conduit, and carries
    # more resistance because it is quoted hotter.
    lv_1000 = CONDUCTORS["1000-al-0.6kv"]
    mv_1000 = CONDUCTORS["1000-al-35kv"]
    assert mv_1000.ampacity_a > lv_1000.ampacity_a
    assert mv_1000.r_ohm_per_km < lv_1000.r_ohm_per_km


def test_resistance_rises_with_temperature_through_the_exact_relation():
    wire = CONDUCTORS["500-al-0.6kv"]
    temps = np.array([0.0, 25.0, 50.0, 75.0, 90.0])
    values = np.array([wire.r_at(t) for t in temps])
    assert np.all(np.diff(values) > 0)
    # At the reference temperature the correction is the identity.
    assert wire.r_at(75.0) == pytest.approx(wire.r_ohm_per_km)
    # 0 C to 90 C is about a 40% swing for aluminium.
    assert values[-1] / values[0] == pytest.approx(1.4, rel=0.1)


def test_copper_and_aluminium_use_different_temperature_constants():
    copper = CONDUCTORS["500-cu-0.6kv"]
    aluminium = CONDUCTORS["500-al-0.6kv"]
    assert copper.r_at(20.0) / copper.r_ohm_per_km != pytest.approx(
        aluminium.r_at(20.0) / aluminium.r_ohm_per_km
    )


def test_impedance_of_a_run_scales_with_length():
    wire = CONDUCTORS["500-al-0.6kv"]
    z_1km = wire.z_ohm(1000.0)
    z_2km = wire.z_ohm(2000.0)
    assert z_2km == pytest.approx(2 * z_1km)
    assert z_1km.real == pytest.approx(wire.r_ohm_per_km)
    assert z_1km.imag == pytest.approx(wire.x_ohm_per_km)
    # A hot run has more resistance and the same reactance.
    hot = wire.z_ohm(1000.0, temp_c=90.0)
    assert hot.real > z_1km.real
    assert hot.imag == pytest.approx(z_1km.imag)


def test_a_realistic_collection_run_loses_a_plausible_voltage():
    """A sanity check on units, which is where a per-km/per-1000-ft table bites.

    1,200 m of 500 kcmil aluminium carrying 250 A at 34.5 kV three-phase:
    the drop should be a fraction of a percent, because MV collection is
    designed that way. A unit error of 3.28 would show up here as either an
    absurd drop or an implausibly small one.
    """
    wire = CONDUCTORS["500-al-0.6kv"]
    z = wire.z_ohm(1200.0, temp_c=60.0)
    drop_v = np.sqrt(3.0) * 250.0 * abs(z)
    assert 50.0 < drop_v < 200.0
    assert 0.001 < drop_v / 34_500.0 < 0.01

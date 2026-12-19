"""Cell temperature, the incidence angle modifier, and the inverter model."""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import an_inverter
from plant.convert import iam, inverter, thermal

INVERTER = an_inverter()


# --------------------------------------------------------------------------
# Cell temperature
# --------------------------------------------------------------------------


def test_no_irradiance_means_the_module_is_at_air_temperature():
    for mount in thermal.SAPM_MOUNTS:
        assert thermal.sapm_cell(0.0, 17.0, 2.0, mount) == pytest.approx(17.0)
    assert thermal.faiman(0.0, 17.0, 2.0) == pytest.approx(17.0)


def test_cell_temperature_rises_with_irradiance_and_falls_with_wind():
    e = np.array([0.0, 250.0, 500.0, 750.0, 1000.0])
    rising = thermal.sapm_cell(e, 25.0, 1.0)
    assert np.all(np.diff(rising) > 0)

    wind = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    cooling = thermal.sapm_cell(1000.0, 25.0, wind)
    assert np.all(np.diff(cooling) < 0)
    assert np.all(np.diff(thermal.faiman(1000.0, 25.0, wind)) < 0)


def test_open_rack_runs_cooler_than_insulated_back():
    """The mount is not a cosmetic label; it is worth about 15 K at full sun."""
    conditions = (1000.0, 25.0, 1.0)
    open_rack = thermal.sapm_cell(*conditions, "open_rack_glass_polymer")
    insulated = thermal.sapm_cell(*conditions, "insulated_back_glass_polymer")
    assert float(insulated) - float(open_rack) > 10.0


def test_the_rise_at_full_sun_is_in_the_published_range():
    """A module in open rack at 1000 W/m2 runs 25-30 K above ambient.

    Asserted as a band because it is a physical expectation rather than a
    fitted number: a thermal model that puts the rise at 5 K or 60 K is
    wrong in a way no amount of agreement with a reference would excuse.
    """
    rise = float(thermal.sapm_cell(1000.0, 20.0, 1.0, "open_rack_glass_polymer")) - 20.0
    assert 20.0 < rise < 35.0
    faiman_rise = float(thermal.faiman(1000.0, 20.0, 1.0)) - 20.0
    assert 20.0 < faiman_rise < 35.0


def test_the_two_thermal_models_differ_in_their_high_wind_limit():
    """The reason both exist, and the reason neither is 'the accurate one'.

    Faiman's rise decays like 1/W, which is a heat balance. SAPM's
    back-surface rise decays exponentially, which is a fit, so it falls
    faster once the wind leaves the range it was fitted on - at 40 m/s SAPM
    puts the back surface 1.4 K above ambient and Faiman puts it at 3.3 K.

    SAPM's *cell* temperature does not decay to ambient at all, because its
    ΔT term is a conduction gradient across the laminate and carries no wind
    dependence. At 1000 W/m2 the cell stays at least ΔT above the back
    surface however hard it blows, which is correct and is the kind of
    structural difference a comparison against a single reference value
    cannot show.
    """
    wind = np.array([20.0, 40.0])
    mount = "open_rack_glass_polymer"
    module_rise = thermal.sapm_module(1000.0, 20.0, wind, mount) - 20.0
    faiman_rise = thermal.faiman(1000.0, 20.0, wind) - 20.0

    assert module_rise[0] / module_rise[1] > faiman_rise[0] / faiman_rise[1]
    assert faiman_rise[0] / faiman_rise[1] == pytest.approx(2.0, rel=0.1)

    cell_rise = thermal.sapm_cell(1000.0, 20.0, wind, mount) - 20.0
    delta_t = thermal.SAPM_MOUNTS[mount].delta_t
    assert np.all(cell_rise > delta_t)


def test_module_temperature_is_below_cell_temperature_in_the_sun():
    """ΔT is the gradient across the laminate and has a sign."""
    module = thermal.sapm_module(1000.0, 25.0, 1.0, "open_rack_glass_polymer")
    cell = thermal.sapm_cell(1000.0, 25.0, 1.0, "open_rack_glass_polymer")
    assert float(cell) - float(module) == pytest.approx(3.0)


def test_an_unknown_mount_is_an_error_not_a_default():
    with pytest.raises(KeyError):
        thermal.sapm_cell(1000.0, 25.0, 1.0, "roof_mounted_somehow")


# --------------------------------------------------------------------------
# Incidence angle modifier
# --------------------------------------------------------------------------


@pytest.mark.parametrize("model", [iam.physical, iam.ashrae])
def test_iam_is_one_at_normal_incidence(model):
    """By normalization: the reference measurement already contains the glass."""
    assert float(model(0.0)) == pytest.approx(1.0)


@pytest.mark.parametrize("model", [iam.physical, iam.ashrae])
def test_iam_is_zero_beyond_ninety_degrees(model):
    """Edge-on and back-lit are every hour before sunrise and after sunset."""
    assert np.all(model(np.array([90.0, 100.0, 180.0])) == 0.0)


@pytest.mark.parametrize("model", [iam.physical, iam.ashrae])
def test_iam_decreases_monotonically_and_never_goes_negative(model):
    angles = np.linspace(0.0, 89.0, 90)
    values = model(angles)
    assert np.all(np.diff(values) <= 1e-12)
    assert np.all(values >= 0.0)


def test_iam_is_nearly_flat_to_sixty_degrees_then_falls_steeply():
    """The shape is what makes IAM a morning-and-evening loss, not a constant."""
    assert float(iam.physical(60.0)) > 0.9
    assert float(iam.physical(80.0)) < 0.7
    assert float(iam.physical(89.0)) < 0.15


def test_ashrae_tracks_the_physical_model_to_sixty_degrees_then_diverges():
    """Published work uses both, so the gap between them is worth pinning.

    The one-parameter secant form holds to within a point out to 60 degrees
    and then runs away: 1.9 points at 65, 4.4 at 70, 12.8 at 80. Those are
    the grazing-incidence hours, so a model that uses ASHRAE overstates
    morning and evening output rather than being uniformly optimistic.
    """
    to_sixty = np.linspace(0.0, 60.0, 31)
    assert np.max(np.abs(iam.physical(to_sixty) - iam.ashrae(to_sixty))) < 0.01

    beyond = np.array([70.0, 80.0])
    gap = iam.ashrae(beyond) - iam.physical(beyond)
    assert np.all(gap > 0.03)  # ASHRAE is the optimistic one out here
    assert np.all(np.diff(gap) > 0)  # and it gets worse with angle


# --------------------------------------------------------------------------
# Inverter
# --------------------------------------------------------------------------


def test_ac_power_never_exceeds_the_nameplate():
    p_dc = np.linspace(0.0, INVERTER.pdco_w * 2.0, 50)
    v_dc = np.full_like(p_dc, INVERTER.vdco_v)
    assert np.all(inverter.sandia(INVERTER, p_dc, v_dc) <= INVERTER.paco_w + 1e-9)


def test_below_the_starting_power_the_unit_is_a_load():
    """Night tare is negative AC power, and summing a year must keep it."""
    v = INVERTER.vdco_v
    assert float(inverter.sandia(INVERTER, 0.0, v)) == pytest.approx(-INVERTER.pnt_w)
    below = INVERTER.pso_w * 0.5
    assert float(inverter.sandia(INVERTER, below, v)) < 0.0


def test_zero_dc_power_never_produces_ac_power():
    """The bug the pvlib cross-check found: a negative corrected Pso.

    For 8 of the 2,343 CEC inverters the voltage-corrected starting power
    goes negative inside the MPPT window, and thresholding the night-tare
    condition on it reports AC power from zero DC input. Checked across the
    whole window rather than at the fitting voltage, because the fitting
    voltage is exactly where the problem does not appear.
    """
    voltages = np.linspace(INVERTER.mppt_low_v, INVERTER.mppt_high_v, 25)
    at_zero = inverter.sandia(INVERTER, np.zeros_like(voltages), voltages)
    assert np.all(at_zero <= 0.0)


def test_efficiency_is_plausible_and_falls_at_low_loading():
    loadings = np.array([0.05, 0.1, 0.2, 0.5, 0.75, 1.0])
    p_dc = loadings * INVERTER.pdco_w
    v_dc = np.full_like(p_dc, INVERTER.vdco_v)
    efficiency = inverter.sandia(INVERTER, p_dc, v_dc) / p_dc

    assert np.all(efficiency < 1.0)  # no free energy
    assert efficiency[0] < efficiency[2]  # the low-load rolloff is real
    assert np.all(efficiency[2:] > 0.95)  # a modern central inverter


def test_efficiency_depends_on_dc_voltage():
    """Worth 0.5-1 point across the window, which a constant efficiency misses."""
    voltages = np.array([INVERTER.mppt_low_v, INVERTER.mppt_high_v])
    p_dc = np.full_like(voltages, INVERTER.pdco_w * 0.5)
    efficiency = inverter.sandia(INVERTER, p_dc, voltages) / p_dc
    assert abs(efficiency[0] - efficiency[1]) > 1e-3


def test_outside_the_mppt_window_is_nan_by_default():
    """A plausible number here is how a string sizing error reaches a model."""
    below = INVERTER.mppt_low_v - 50.0
    p_dc = INVERTER.pdco_w * 0.5
    assert np.isnan(float(inverter.sandia(INVERTER, p_dc, below)))
    assert float(inverter.sandia(INVERTER, p_dc, below, outside_window="zero")) == 0.0
    assert np.isfinite(
        float(inverter.sandia(INVERTER, p_dc, below, outside_window="ignore"))
    )
    assert bool(inverter.in_mppt_window(INVERTER, below)) is False


def test_an_unknown_outside_window_mode_is_rejected():
    with pytest.raises(ValueError, match="outside_window"):
        inverter.sandia(INVERTER, 1.0, INVERTER.vdco_v, outside_window="clip")


def test_clipping_appears_only_above_the_rating():
    p_dc = np.array([0.5, 0.9, 1.0, 1.2, 1.5]) * INVERTER.pdco_w
    v_dc = np.full_like(p_dc, INVERTER.vdco_v)
    loss = inverter.clipping_loss_w(INVERTER, p_dc, v_dc)
    assert loss[0] == 0.0
    assert np.all(np.diff(loss[2:]) > 0)
    assert np.all(loss >= 0.0)


def test_clipping_accounts_for_exactly_what_the_rating_removed():
    """Where there is clipping loss, the output must be sitting on the rating.

    The pair has to add up: if the model reports clipping it must also be
    reporting Paco, and if it reports less than Paco there is nothing being
    clipped. A loss waterfall built on a pair that does not reconcile would
    double-count or lose energy without either showing up as an error.
    """
    p_dc = np.linspace(0.1, 2.0, 40) * INVERTER.pdco_w
    v_dc = np.full_like(p_dc, INVERTER.vdco_v)
    p_ac = inverter.sandia(INVERTER, p_dc, v_dc)
    loss = inverter.clipping_loss_w(INVERTER, p_dc, v_dc)

    clipping = loss > 0.0
    assert np.all(p_ac[clipping] == pytest.approx(INVERTER.paco_w))
    assert np.all(p_ac[~clipping] < INVERTER.paco_w)


def test_clipping_loss_is_zero_outside_the_window_where_power_is_undefined():
    below = INVERTER.mppt_low_v - 50.0
    assert float(inverter.clipping_loss_w(INVERTER, INVERTER.pdco_w * 2, below)) == 0.0

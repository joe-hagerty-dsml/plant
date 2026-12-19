"""The single-diode model, asserted as physics rather than as stored numbers.

The strongest available check needs no reference implementation at all: a
solved point must satisfy the equation it was solved from. Everything else
here is a property - a sign, a limit, a monotonicity - that would survive a
refactor of the solver and would not survive a mistake in it.
"""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import a_module
from plant.convert.single_diode import (
    _lambertw_exp,
    calcparams_cec,
    i_from_v,
    i_sc,
    max_power_point,
    solve,
    v_from_i,
    v_oc,
)

MODULE = a_module()
BIG = a_module("Aptos Solar Technology LLC DNA-144-BFN10-605W-DG")


def residual(params, v, i):
    """``I_L - I_0(e^{(V+IR_s)/a} - 1) - (V+IR_s)/R_{sh} - I``, which is zero.

    This is the definition of the single-diode model. Any (V, I) the solver
    returns must satisfy it, whatever route the solver took.
    """
    drop = v + i * params.resistance_series
    diode = params.saturation_current * (np.expm1(drop / params.nnsvth))
    shunt = np.where(
        np.isinf(params.resistance_shunt), 0.0, drop / params.resistance_shunt
    )
    return params.photocurrent - diode - shunt - i


@pytest.mark.parametrize("module", [MODULE, BIG])
def test_the_solved_point_satisfies_the_equation(module):
    """The check that needs no reference implementation."""
    ee = np.array([50.0, 200.0, 600.0, 1000.0, 1100.0])
    tc = np.array([-10.0, 5.0, 25.0, 45.0, 70.0])
    params = calcparams_cec(module, ee, tc)
    v_mp, i_mp, _ = max_power_point(params)

    # Scaled by the photocurrent, so the tolerance means "a part in 10^9 of
    # the current flowing" rather than "a part in 10^9 of an amp".
    scaled = residual(params, v_mp, i_mp) / params.photocurrent
    assert np.max(np.abs(scaled)) < 1e-9


@pytest.mark.parametrize("module", [MODULE, BIG])
def test_the_curve_satisfies_the_equation_everywhere(module):
    params = calcparams_cec(module, 800.0, 35.0)
    voltages = np.linspace(0.0, float(v_oc(params)) * 0.999, 25)
    currents = i_from_v(params, voltages)
    scaled = residual(params, voltages, currents) / params.photocurrent
    assert np.max(np.abs(scaled)) < 1e-9


def test_i_from_v_and_v_from_i_are_inverses():
    """Both directions use Lambert W, and both must land on the same curve."""
    params = calcparams_cec(MODULE, 700.0, 30.0)
    currents = np.linspace(0.1, float(i_sc(params)) * 0.98, 20)
    voltages = v_from_i(params, currents)
    assert np.allclose(i_from_v(params, voltages), currents, rtol=1e-9, atol=1e-9)


def test_reference_conditions_reproduce_the_published_curve_points():
    """At STC the model must return the list's own Isc, Voc, Vmp and Imp.

    These four columns are fitted inputs to the CEC parameter set, so this
    is a consistency check on the translation rather than on the physics -
    which is exactly what makes it a good test of the translation.
    """
    point = solve(MODULE, 1000.0, 25.0)
    assert float(point.i_sc) == pytest.approx(MODULE.i_sc_ref, rel=1e-6)
    assert float(point.v_oc) == pytest.approx(MODULE.v_oc_ref, rel=1e-6)
    assert float(point.v_mp) == pytest.approx(MODULE.v_mp_ref, rel=1e-6)
    assert float(point.i_mp) == pytest.approx(MODULE.i_mp_ref, rel=1e-6)


def test_power_at_stc_is_close_to_but_not_equal_to_the_nameplate():
    """The CEC fit has its own residual against its own STC column.

    Asserted as a band rather than a number: the point is that the residual
    exists and is small for this part, not what its exact value is. The
    distribution over the whole library, and its tail, is in
    docs/pvlib-crosscheck.md.
    """
    ratio = float(solve(MODULE, 1000.0, 25.0).p_mp) / MODULE.stc_w
    assert 0.99 < ratio < 1.01
    assert ratio != 1.0


def test_zero_irradiance_produces_nothing_and_no_warning():
    """A night hour is the most common hour in the year."""
    with np.errstate(all="raise"):
        point = solve(MODULE, 0.0, 10.0)
    assert float(point.p_mp) == 0.0
    assert float(point.i_sc) == 0.0
    assert float(point.v_oc) == 0.0


def test_power_rises_with_irradiance_and_falls_with_temperature():
    irradiance = np.array([100.0, 300.0, 600.0, 1000.0])
    power = solve(MODULE, irradiance, 25.0).p_mp
    assert np.all(np.diff(power) > 0)

    temps = np.array([0.0, 25.0, 50.0, 75.0])
    power = solve(MODULE, 1000.0, temps).p_mp
    assert np.all(np.diff(power) < 0)


def test_the_power_temperature_coefficient_matches_the_published_gamma():
    """gamma_pmp is not an input to the model, so reproducing it is a test.

    The single-diode parameters determine the temperature behavior; the CEC
    publishes the resulting coefficient separately. If the translation is
    right the two agree to within the fit's own accuracy, which is a few
    percent of the coefficient - not of the power.
    """
    power = solve(MODULE, 1000.0, np.array([15.0, 35.0])).p_mp
    modelled = 100.0 * (power[1] - power[0]) / (20.0 * MODULE.stc_w)
    assert modelled == pytest.approx(MODULE.gamma_pmp, rel=0.05)


def test_open_circuit_voltage_rises_as_it_gets_colder():
    """This is the constraint that sizes a string against vdc_max.

    A string is sized on the coldest expected morning, so the sign of this
    relation is load-bearing rather than incidental.
    """
    voc = solve(MODULE, 1000.0, np.array([-20.0, 0.0, 25.0, 50.0])).v_oc
    assert np.all(np.diff(voc) < 0)
    # And the cold-morning value is meaningfully above the reference.
    assert float(voc[0]) > MODULE.v_oc_ref * 1.1


def test_the_adjust_correction_changes_temperature_behaviour_only():
    """Dropping Adjust is invisible at 25 C and wrong everywhere else.

    This is the test that would have caught the most common implementation
    mistake in the CEC model.
    """
    from dataclasses import replace

    without = replace(MODULE, adjust_pct=0.0)

    at_reference = solve(MODULE, 1000.0, 25.0).p_mp
    without_at_reference = solve(without, 1000.0, 25.0).p_mp
    assert float(at_reference) == pytest.approx(float(without_at_reference), rel=1e-12)

    hot = solve(MODULE, 1000.0, 65.0).p_mp
    without_hot = solve(without, 1000.0, 65.0).p_mp
    assert float(hot) != pytest.approx(float(without_hot), rel=1e-6)


def test_the_maximum_power_point_is_actually_the_maximum():
    """A search that returns a local point on a unimodal curve is still wrong."""
    params = calcparams_cec(MODULE, 900.0, 40.0)
    v_mp, _, p_mp = max_power_point(params)
    sweep = np.linspace(0.0, float(v_oc(params)), 4001)
    brute = np.max(sweep * i_from_v(params, sweep))
    assert float(p_mp) >= brute - 1e-6
    assert 0.0 < float(v_mp) < float(v_oc(params))


def test_short_circuit_current_is_just_below_photocurrent():
    """Isc is less than IL by the shunt and series losses, never more."""
    params = calcparams_cec(MODULE, 1000.0, 25.0)
    assert float(i_sc(params)) < float(params.photocurrent)
    assert float(i_sc(params)) > 0.99 * float(params.photocurrent)


def test_lambertw_in_the_log_domain_agrees_with_the_direct_form():
    """The overflow-safe branch must match the exact one where both work.

    The crossover is at y = 500; the direct form is exact below it and
    overflows above, so the two are compared on a window that straddles the
    switch and the asymptotic branch is checked against its own equation
    beyond it.
    """
    from scipy.special import lambertw

    y = np.linspace(400.0, 499.0, 50)
    assert np.allclose(_lambertw_exp(y), np.real(lambertw(np.exp(y))), rtol=1e-12)

    # Above the crossover, verify w e^w = e^y by taking logs: w + ln w = y.
    big = np.array([500.0, 1000.0, 5000.0, 8000.0, 50_000.0])
    w = _lambertw_exp(big)
    assert np.allclose(w + np.log(w), big, rtol=1e-12)


def test_a_high_shunt_resistance_module_does_not_overflow():
    """The case that motivated the log-domain solve.

    Several hundred CEC modules carry R_sh_ref near 10^6 ohms, which drives
    the argument of the exponential in v_from_i to order 10^4. The naive
    closed form returns nan for every one of them.
    """
    assert BIG.r_sh_ref > 1e5
    point = solve(BIG, np.array([100.0, 1000.0]), np.array([25.0, 25.0]))
    assert np.all(np.isfinite(point.v_oc))
    assert np.all(point.p_mp > 0)


def test_arrays_broadcast_and_scalars_work():
    ee = np.array([[200.0], [1000.0]])
    tc = np.array([10.0, 25.0, 40.0])
    power = solve(MODULE, ee, tc).p_mp
    assert power.shape == (2, 3)
    assert np.isscalar(float(solve(MODULE, 1000.0, 25.0).p_mp))

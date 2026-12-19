"""The Sandia inverter model, and why the MPPT window is the real constraint.

The model is an empirical fit in two variables - DC power and DC voltage -
whose coefficients come straight off the CEC inverter list. It reproduces a
measured efficiency curve well, including the two features a constant
efficiency misses: the steep fall below about 20% loading, and the voltage
dependence, which is worth 0.5-1 point of efficiency between the bottom and
the top of the MPPT window.

**What this model does not know is the MPPT window itself.** Feed it a DC
voltage outside ``[mppt_low_v, mppt_high_v]`` and it will return a plausible
AC power, because nothing in the fitted polynomial knows the window exists.
A real inverter at a DC voltage below its MPPT floor does not track; it
produces nothing. Above its ceiling it disconnects, and above ``vdc_max_v``
it is damaged. :func:`sandia` therefore returns ``nan`` outside the window
by default rather than a number, because a silent plausible number is how a
string sizing error survives to a financial model.

This is the concrete form of the plan's claim about DC/AC ratio. A ratio of
1.3 tells you how much clipping to expect in aggregate; it cannot tell you
that a 28-module string on this inverter sits below the MPPT floor at 45 C
on a July afternoon, which is not a clipping loss but a dead string.

References
----------
King, D. L., Gonzalez, S., Galbraith, G. M., Boyson, W. E. (2007).
*Performance Model for Grid-Connected Photovoltaic Inverters*. SAND2007-5036.
"""

from __future__ import annotations

import numpy as np

from plant.sku.records import InverterSKU

__all__ = ["sandia", "unclipped_ac_w", "in_mppt_window", "clipping_loss_w"]


def in_mppt_window(inverter: InverterSKU, v_dc: np.ndarray | float) -> np.ndarray:
    """Whether the DC voltage is inside the tracking window."""
    v = np.asarray(v_dc, dtype=float)
    return (v >= inverter.mppt_low_v) & (v <= inverter.mppt_high_v)


def _unclipped(
    inverter: InverterSKU, p_dc: np.ndarray, v_dc: np.ndarray
) -> np.ndarray:
    """The fitted polynomial before the AC rating is applied.

    **The voltage-corrected ``B`` is not the starting-power threshold, and
    using it as one was a bug in this module's first version.** The voltage correction
    ``B = P_{so}(1 + C_2 V_r)`` can go negative inside the MPPT window - it
    does for 8 of the 2,343 units in the CEC list, for instance the Yaskawa
    Solectria XGI 1500 at the bottom of its 860 V window, where
    ``B = -36.7 W``. Thresholding the night-tare condition on a negative
    ``B`` means ``P_{dc} = 0`` fails the test, the polynomial is evaluated
    instead, and the model reports 36 W of AC power from zero DC power. The
    cross-check against pvlib found it; see ``docs/pvlib-crosscheck.md``.

    The threshold is therefore the uncorrected ``P_{so}``, which is what
    SAND2007-5036 specifies and what pvlib does, and both callers apply it
    themselves rather than taking it from here.
    """
    v_ref = v_dc - inverter.vdco_v
    a = inverter.pdco_w * (1.0 + inverter.c1 * v_ref)
    b = inverter.pso_w * (1.0 + inverter.c2 * v_ref)
    c = inverter.c0 * (1.0 + inverter.c3 * v_ref)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_ac = (inverter.paco_w / (a - b) - c * (a - b)) * (p_dc - b) + c * (p_dc - b) ** 2
    return p_ac


def unclipped_ac_w(
    inverter: InverterSKU, p_dc: np.ndarray | float, v_dc: np.ndarray | float
) -> np.ndarray:
    """The fitted AC power before the rating and the starting power apply.

    Public because a loss waterfall needs conversion loss and clipping loss
    as separate quantities, and the only way to separate them is to see the
    curve before it was clipped. :func:`sandia` is what to call for an
    answer; this is what to call to decompose one.
    """
    return _unclipped(
        inverter, np.asarray(p_dc, dtype=float), np.asarray(v_dc, dtype=float)
    )


def sandia(
    inverter: InverterSKU,
    p_dc: np.ndarray | float,
    v_dc: np.ndarray | float,
    *,
    outside_window: str = "nan",
) -> np.ndarray:
    """AC power from DC power and DC voltage, in watts.

    Parameters
    ----------
    p_dc, v_dc:
        DC power in W and DC voltage in V at the inverter input, after
        string and combiner losses.
    outside_window:
        What to do when ``v_dc`` leaves the MPPT window.

        - ``"nan"`` (default): return ``nan``. A design that produces these
          hours has a string sizing problem, and the right response is to
          notice it rather than to absorb it.
        - ``"zero"``: return 0 W. Correct for an energy model that has
          already decided to accept the lost hours and wants the annual
          total.
        - ``"ignore"``: evaluate the polynomial anyway. For reproducing
          published results from tools that do not check the window - which
          is most of them.

    Notes
    -----
    The model, with ``V_r = V_{dc} - V_{dco}``:

    .. math::

        A &= P_{dco}(1 + C_1 V_r) \\\\
        B &= P_{so}(1 + C_2 V_r) \\\\
        C &= C_0(1 + C_3 V_r) \\\\
        P_{ac} &= \\left(\\frac{P_{aco}}{A - B} - C(A - B)\\right)(P_{dc} - B)
                  + C(P_{dc} - B)^2

    clipped above at ``P_{aco}``. Below ``P_{so}`` the unit consumes its
    night tare instead of producing, which is returned as a negative AC
    power. That sign convention is the source's and is kept: a plant model
    that sums AC power over a year gets the night consumption for free, and
    one that clips negatives to zero silently loses it.
    """
    if outside_window not in {"nan", "zero", "ignore"}:
        raise ValueError(
            f"outside_window must be 'nan', 'zero' or 'ignore', not {outside_window!r}"
        )

    pdc = np.asarray(p_dc, dtype=float)
    vdc = np.asarray(v_dc, dtype=float)

    p_ac = _unclipped(inverter, pdc, vdc)
    p_ac = np.minimum(p_ac, inverter.paco_w)
    # Below the starting power the unit is not inverting; it is a load. The
    # threshold is the uncorrected Pso, not the voltage-corrected B - see
    # the note in _unclipped.
    p_ac = np.where(pdc < inverter.pso_w, -abs(inverter.pnt_w), p_ac)

    if outside_window != "ignore":
        inside = in_mppt_window(inverter, vdc)
        fill = np.nan if outside_window == "nan" else 0.0
        p_ac = np.where(inside, p_ac, fill)

    return p_ac


def clipping_loss_w(
    inverter: InverterSKU,
    p_dc: np.ndarray | float,
    v_dc: np.ndarray | float,
) -> np.ndarray:
    """AC power lost to the inverter's rating, in watts.

    The difference between what the unit would have produced from this DC
    input and what its AC rating allows. Reported separately from conversion
    loss because they are different decisions: conversion loss is bought
    with the inverter, clipping loss is bought with the DC/AC ratio, and a
    loss waterfall that merges them cannot tell a sizing question from a
    procurement one.
    """
    pdc = np.asarray(p_dc, dtype=float)
    vdc = np.asarray(v_dc, dtype=float)
    unclipped = _unclipped(inverter, pdc, vdc)
    loss = np.maximum(unclipped - inverter.paco_w, 0.0)
    # No clipping below the starting power: there is nothing to clip.
    loss = np.where(pdc < inverter.pso_w, 0.0, loss)
    return np.where(in_mppt_window(inverter, vdc), loss, 0.0)

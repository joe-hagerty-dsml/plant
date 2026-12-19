"""The single-diode model: CEC parameters to an I-V curve to a power point.

Two steps, kept separate because they fail differently.

:func:`calcparams_cec` translates the five reference parameters the CEC
publishes to the irradiance and cell temperature of an hour. It is algebra
over published coefficients and it cannot fail, only be wrong in ways that a
comparison against the source's own ``STC`` column will catch.

:func:`solve` then solves the implicit single-diode equation

.. math::

    I = I_L - I_0 \\left(e^{(V + I R_s)/a} - 1\\right) - \\frac{V + I R_s}{R_{sh}}

which is transcendental in ``I``, and this is where numerics live. The
solution is exact in the Lambert W function, so no iteration is needed for a
point on the curve - but the naive implementation overflows, and it overflows
for perfectly ordinary modules rather than for pathological ones. See
:func:`_lambertw_exp` for what is done about that, which is the one piece of
this module that is not textbook.

The maximum power point needs a search regardless, because the ``V`` that
maximizes ``V I(V)`` has no closed form. A vectorized golden-section is used:
it is derivative-free, it cannot overshoot out of the bracket, and its
iteration count is fixed, so an 8,760-hour year costs a known number of
Lambert W evaluations rather than a data-dependent one.

**On the CEC ``Adjust`` parameter.** The six-parameter model fits
short-circuit current and maximum-power temperature behavior with the same
current coefficient and cannot satisfy both, so the CEC fit publishes a
correction: the effective coefficient is ``alpha_sc * (1 - Adjust/100)``.
Skipping it is the single most common way to get temperature behavior wrong
by a few percent while every STC number still checks out, because at 25 C it
has no effect at all.

References
----------
De Soto, W., Klein, S. A., Beckman, W. A. (2006). "Improvement and validation
of a model for photovoltaic array performance." *Solar Energy* 80(1), 78-88.

Jain, A., Kapoor, A. (2004). "Exact analytical solutions of the parameters of
real solar cells using Lambert W-function." *Solar Energy Materials and Solar
Cells* 81(2), 269-277.

Dobos, A. (2012). *An Improved Coefficient Calculator for the California
Energy Commission 6 Parameter Photovoltaic Module Model*. NREL/JA-5500-56019.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import lambertw

from plant.sku.records import ModuleSKU

__all__ = [
    "BOLTZMANN_EV",
    "DiodeParams",
    "OperatingPoint",
    "calcparams_cec",
    "i_from_v",
    "v_from_i",
    "v_oc",
    "i_sc",
    "max_power_point",
    "solve",
]

#: Boltzmann constant in eV/K. The band-gap term is in eV, so this is the
#: form that keeps the exponent dimensionless without a unit conversion
#: hiding inside it.
BOLTZMANN_EV = 8.617332478e-05

#: Reference condition for the CEC parameters: 1000 W/m2, 25 C cell, AM1.5.
IRRADIANCE_REF = 1000.0
TEMPERATURE_REF_C = 25.0

#: Silicon band gap at 25 C and its temperature coefficient, as fitted by
#: De Soto. Used for every technology in the CEC list, which is a known
#: approximation for thin film and is the source's approximation, not one
#: introduced here.
EG_REF_EV = 1.121
DEG_DT = -0.0002677


@dataclass(frozen=True)
class DiodeParams:
    """The five single-diode parameters at one operating condition.

    All arrays broadcast together. ``nnsvth`` is the modified ideality
    factor ``n * N_s * k * T_cell / q`` in volts - the same quantity the CEC
    calls ``a_ref`` at the reference temperature.
    """

    photocurrent: np.ndarray
    saturation_current: np.ndarray
    resistance_series: np.ndarray
    resistance_shunt: np.ndarray
    nnsvth: np.ndarray


@dataclass(frozen=True)
class OperatingPoint:
    """Where a module sits on its I-V curve.

    ``p_mp`` is reported alongside ``v_mp`` and ``i_mp`` rather than left to
    the caller to multiply, because the three must be consistent and a
    caller who multiplies a rounded pair will find they are not.
    """

    i_sc: np.ndarray
    v_oc: np.ndarray
    i_mp: np.ndarray
    v_mp: np.ndarray
    p_mp: np.ndarray


def calcparams_cec(
    module: ModuleSKU,
    effective_irradiance: np.ndarray | float,
    temp_cell: np.ndarray | float,
) -> DiodeParams:
    """Translate CEC reference parameters to an operating condition.

    Parameters
    ----------
    module:
        A record from the CEC module list.
    effective_irradiance:
        Plane-of-array irradiance *after* reflection and spectral losses, in
        W/m2. The name is the convention and it matters: passing raw POA
        irradiance here double-counts nothing but silently omits the IAM
        correction, which is 2-3% of annual energy. See
        :mod:`plant.convert.iam`.
    temp_cell:
        Cell temperature in C, not module back-surface temperature and not
        ambient. See :mod:`plant.convert.thermal`.

    Notes
    -----
    Shunt resistance scales as ``1/E`` without bound, so at ``E = 0`` it is
    infinite and the current is zero. Zero irradiance is handled by
    returning ``inf`` shunt resistance rather than by dividing and getting a
    warning: a night hour is the most common hour in the year and it should
    not produce a runtime warning 4,000 times per simulation.
    """
    ee = np.asarray(effective_irradiance, dtype=float)
    tc = np.asarray(temp_cell, dtype=float)

    tc_k = tc + 273.15
    tref_k = TEMPERATURE_REF_C + 273.15

    # The Adjust correction. At 25 C the (Tc - 25) factor is zero and this
    # has no effect, which is why an implementation that omits it passes
    # every STC check.
    alpha_sc_adjusted = module.alpha_sc * (1.0 - module.adjust_pct / 100.0)

    nnsvth = module.a_ref * (tc_k / tref_k)

    photocurrent = (ee / IRRADIANCE_REF) * (
        module.i_l_ref + alpha_sc_adjusted * (tc - TEMPERATURE_REF_C)
    )
    photocurrent = np.maximum(photocurrent, 0.0)

    eg = EG_REF_EV * (1.0 + DEG_DT * (tc - TEMPERATURE_REF_C))
    saturation_current = (
        module.i_o_ref
        * (tc_k / tref_k) ** 3
        * np.exp((EG_REF_EV / tref_k - eg / tc_k) / BOLTZMANN_EV)
    )

    with np.errstate(divide="ignore"):
        resistance_shunt = np.where(
            ee > 0.0, module.r_sh_ref * (IRRADIANCE_REF / np.where(ee > 0, ee, 1.0)), np.inf
        )

    return DiodeParams(
        photocurrent=np.broadcast_to(photocurrent, np.broadcast(ee, tc).shape).copy(),
        saturation_current=np.broadcast_to(
            saturation_current, np.broadcast(ee, tc).shape
        ).copy(),
        resistance_series=np.full(np.broadcast(ee, tc).shape, float(module.r_s)),
        resistance_shunt=np.broadcast_to(
            resistance_shunt, np.broadcast(ee, tc).shape
        ).copy(),
        nnsvth=np.broadcast_to(nnsvth, np.broadcast(ee, tc).shape).copy(),
    )


def _lambertw_exp(y: np.ndarray) -> np.ndarray:
    """``W(exp(y))``, without forming ``exp(y)`` when it would overflow.

    The analytic solution of the single-diode equation needs ``W(c * e^q)``,
    and ``q`` is routinely large. For ``v_from_i`` on a module with a
    1,352 ohm shunt resistance, the argument of the exponential is
    ``(I_L + I_0 - I) / (a G_sh)``, which is of order 8,000 - so ``exp(q)``
    is ``inf`` in double precision and the closed-form solution evaluates to
    ``nan`` for an entirely ordinary module at an entirely ordinary current.
    This is not an edge case; it is most of the curve.

    The fix is to solve ``w + ln w = y`` directly, which is the same equation
    (``w e^w = e^y``) with the overflow factored out. Below ``y = 500`` the
    exponential is representable and :func:`scipy.special.lambertw` is used
    as-is; above it, Newton iterations from the standard asymptotic start
    ``w0 = y - ln y`` converge in three or four steps, and five are taken.

    The iteration is on ``f(w) = w + ln w - y``, whose derivative
    ``1 + 1/w`` is bounded and positive for ``w > 0``, so there is no
    division by a small number and no bracketing to maintain.
    """
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)

    small = y < 500.0
    if np.any(small):
        out[small] = np.real(lambertw(np.exp(y[small])))

    large = ~small
    if np.any(large):
        yl = y[large]
        w = yl - np.log(yl)
        for _ in range(5):
            w = w - (w + np.log(w) - yl) / (1.0 + 1.0 / w)
        out[large] = w

    return out


def i_from_v(params: DiodeParams, v: np.ndarray | float) -> np.ndarray:
    """Current at voltage ``v``, from the exact Lambert W solution.

    Substituting ``u = (V + I R_s)/a`` turns the single-diode equation into
    ``A u = B - C e^u`` with ``A = a (1 + R_s/R_{sh})``,
    ``B = R_s (I_L + I_0) + V`` and ``C = R_s I_0``, whose solution is
    ``u = B/A - W((C/A) e^{B/A})``. The current follows from ``u``.
    """
    v = np.asarray(v, dtype=float)
    il = params.photocurrent
    i0 = params.saturation_current
    rs = params.resistance_series
    rsh = params.resistance_shunt
    a = params.nnsvth

    gsh = np.where(np.isinf(rsh), 0.0, 1.0 / np.where(np.isinf(rsh), 1.0, rsh))
    denom = a * (1.0 + rs * gsh)

    # log(C/A) + B/A, so that the exponential is never formed explicitly.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c_over_a = np.log(rs * i0) - np.log(denom)
        q = (rs * (il + i0) + v) / denom
        w = _lambertw_exp(log_c_over_a + q)
        current = (il + i0 - v * gsh) / (1.0 + rs * gsh) - (a / rs) * w

    # A module with no photocurrent produces no current at any forward
    # voltage. Stated explicitly rather than left to the algebra, which
    # returns a tiny negative number from the difference of two terms that
    # should both be zero.
    return np.where(il > 0.0, current, 0.0)


def v_from_i(params: DiodeParams, i: np.ndarray | float) -> np.ndarray:
    """Voltage at current ``i``, from the exact Lambert W solution.

    The dual substitution: with ``w = (V + I R_s)/a``, the equation becomes
    ``a G_{sh} w + I_0 e^w = I_L + I_0 - I``, solved the same way. Requires
    a finite shunt resistance; at zero irradiance there is no voltage to
    find and the result is zero.
    """
    i = np.asarray(i, dtype=float)
    il = params.photocurrent
    i0 = params.saturation_current
    rs = params.resistance_series
    rsh = params.resistance_shunt
    a = params.nnsvth

    gsh = np.where(np.isinf(rsh), 0.0, 1.0 / np.where(np.isinf(rsh), 1.0, rsh))

    with np.errstate(divide="ignore", invalid="ignore"):
        scale = a * gsh
        argument = (il + i0 - i) / scale
        log_c = np.log(i0) - np.log(scale)
        w = argument - _lambertw_exp(log_c + argument)
        voltage = a * w - i * rs

    return np.where((il > 0.0) & np.isfinite(voltage), voltage, 0.0)


def v_oc(params: DiodeParams) -> np.ndarray:
    """Open-circuit voltage."""
    return v_from_i(params, 0.0)


def i_sc(params: DiodeParams) -> np.ndarray:
    """Short-circuit current."""
    return i_from_v(params, 0.0)


def _golden_section_max(
    f, lo: np.ndarray, hi: np.ndarray, iterations: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized golden-section maximization of a unimodal ``f`` on ``[lo, hi]``.

    Power on an I-V curve is unimodal in voltage, which is what makes a
    derivative-free bracket search appropriate: it cannot leave the bracket,
    it needs no second derivative, and 60 iterations shrink the interval by
    ``0.618 ** 60``, which is below double precision for any realistic
    voltage range. Fixed iteration count rather than a tolerance test, so
    that the cost of a year is known in advance and does not depend on the
    weather.
    """
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    lo = np.asarray(lo, dtype=float).copy()
    hi = np.asarray(hi, dtype=float).copy()

    x1 = hi - invphi * (hi - lo)
    x2 = lo + invphi * (hi - lo)
    f1, f2 = f(x1), f(x2)

    for _ in range(iterations):
        take_left = f1 >= f2
        hi = np.where(take_left, x2, hi)
        lo = np.where(take_left, lo, x1)
        x1 = hi - invphi * (hi - lo)
        x2 = lo + invphi * (hi - lo)
        f1, f2 = f(x1), f(x2)

    x = 0.5 * (lo + hi)
    return x, f(x)


def max_power_point(params: DiodeParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(v_mp, i_mp, p_mp)``, by golden-section search on ``V I(V)``.

    Bracketed by zero and the open-circuit voltage, which is the exact
    bracket: power is zero at both ends and positive between them, so the
    maximum is interior wherever there is any photocurrent at all.
    """
    voc = v_oc(params)

    def power(v: np.ndarray) -> np.ndarray:
        return v * i_from_v(params, v)

    v_mp, p_mp = _golden_section_max(power, np.zeros_like(voc), voc)
    i_mp = np.where(v_mp > 0.0, p_mp / np.where(v_mp > 0.0, v_mp, 1.0), 0.0)
    return v_mp, i_mp, p_mp


def solve(
    module: ModuleSKU,
    effective_irradiance: np.ndarray | float,
    temp_cell: np.ndarray | float,
) -> OperatingPoint:
    """CEC parameters to the four curve points, in one call.

        >>> import numpy as np
        >>> from plant.convert.single_diode import solve
        >>> from tests.fixtures import SAMPLE_MODULE     # doctest: +SKIP
        >>> point = solve(SAMPLE_MODULE, 1000.0, 25.0)   # doctest: +SKIP

    At STC the resulting ``p_mp`` should reproduce the module's own ``STC``
    column to within the fit's own residual. ``tests/test_single_diode.py``
    asserts that across the whole CEC list and reports the distribution,
    because a conversion stack that cannot reproduce the nameplate of the
    part it was given has nothing further worth checking.
    """
    params = calcparams_cec(module, effective_irradiance, temp_cell)
    v_mp, i_mp, p_mp = max_power_point(params)
    return OperatingPoint(
        i_sc=i_sc(params),
        v_oc=v_oc(params),
        i_mp=i_mp,
        v_mp=v_mp,
        p_mp=p_mp,
    )

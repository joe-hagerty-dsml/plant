"""The DC side, solved as one circuit rather than derated in stages.

The usual way to model DC wiring loss is to find each module's maximum power
point, multiply up, and subtract ``I²R``. That is wrong, and it is wrong in a
direction that flatters the design.

A maximum power point tracker does not track the modules. It tracks the
array **as seen at its own terminals**, with the wiring in the circuit. Adding
series resistance moves the maximum to a different current, and at that new
operating point the modules are no longer at their individual maxima. So the
real loss has two parts: the ``I²R`` dissipated in the copper, and a second,
smaller term from the modules being held off their own best point. Subtracting
``I²R`` from the ideal captures the first and silently ignores the second.

**Both are computed exactly here, because the series-parallel composition of
the single-diode model is exact.** For ``N`` modules in series and ``M``
strings in parallel:

.. math::

    I_L' = M I_L, \\quad I_0' = M I_0, \\quad a' = N a, \\quad
    R_s' = \\frac{N}{M} R_s, \\quad R_{sh}' = \\frac{N}{M} R_{sh}

and external wiring resistance adds straight onto ``R_s'``, because the
voltage drop it causes enters the equation through the same ``V + I R_s``
group. One call to the same Lambert W solver the module model uses therefore
gives the array's true operating point with the wiring in circuit, with no
iteration and no approximation. The decomposition into resistive loss and
displacement loss falls out by comparing against the ideal.

**What the inverter does at its limits is modelled, not flagged.** Below the
MPPT floor the inverter does not stop tracking and report ``nan``; it holds
the array at the floor and takes what the array gives there, which is less
than the maximum but not nothing — provided open-circuit voltage is above the
floor at all. Above the DC current limit it backs up the I-V curve to a
higher voltage. Both are solved for exactly, both are reported as their own
loss category, and both are invisible to a DC/AC ratio.

**Conductor temperature is solved, not assumed.** Resistance depends on
temperature, temperature depends on the heating, and the heating depends on
the current that the resistance helped determine. The fixed point converges in
two passes because the coupling is weak; it is iterated rather than ignored
because ignoring it understates midday loss by roughly a tenth of itself.

What is *not* modelled, named here so the omission is not mistaken for an
oversight:

- **Module mismatch.** Every module in a string is the same part at the same
  irradiance and the same temperature, so the array's own maximum is exactly
  ``M N`` module maxima. Real arrays lose 1-2% to parameter spread, partial
  shading between rows, and differential soiling. The spread needs a
  distribution the CEC list does not publish; row-to-row shading needs the
  geometry that arrives in phase 3. :class:`~plant.electrical.topology.PlantDesign`
  carries ``mismatch_derate`` as an explicit assumption for comparison runs.
- **Diode and connector losses.** String blocking diodes, fuse holders and
  MC4 connectors are each milliohms, collectively perhaps 0.05%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.convert.single_diode import (
    DiodeParams,
    calcparams_cec,
    i_from_v,
    max_power_point,
    v_from_i,
    v_oc,
)
from plant.electrical.topology import ArrayBlock

__all__ = ["BlockDC", "block_params", "external_resistance_ohm", "solve_block"]

#: Rise of a DC conductor above ambient at its full rated current, in kelvin.
#: Heating scales with the square of loading, so this is the coefficient of
#: that relation rather than a fixed adder. 30 K is the conventional design
#: assumption for a conductor in conduit worked near its ampacity; the rise at
#: the loading a PV string actually sees is a fraction of it.
CONDUCTOR_RISE_AT_RATING_K = 30.0


@dataclass(frozen=True)
class BlockDC:
    """One inverter block's DC operating point, hour by hour, with its losses.

    Every field is an array over the simulated hours. All loss fields are in
    watts and all are non-negative by construction, so that

    ``ideal_w = p_dc_w + wiring_w + displacement_w + window_w + current_limit_w``

    holds exactly. :mod:`plant.electrical.losses` relies on it, and
    ``tests/test_electrical.py`` asserts it to float precision rather than to a
    tolerance.

    Parameters
    ----------
    ideal_w:
        What the modules would make at their own maximum power points with no
        wiring and no inverter: ``M N P_mp``. The ceiling everything else is
        measured against.
    p_dc_w, v_dc_v, i_dc_a:
        At the inverter's DC terminals, after wiring, after the MPPT window
        and after the current limit. This is what the inverter model is fed.
    wiring_w:
        ``I²R`` in the string home runs and the combiner-to-inverter run, at
        the solved conductor temperature and at the array's own maximum
        power point.
    displacement_w:
        The modules held off their own maxima by the series resistance in the
        circuit. Zero when there is no wiring resistance, which is the
        identity ``tests/test_electrical.py`` pins.

        Both of these are measured **at the array's maximum power point**,
        which is where the circuit sits whenever no limit is clamping it.
        The extra copper dissipated while the inverter holds the array
        somewhere else is charged to the clamp that moved it, not to the
        copper. Every term is therefore terminal watts foregone against one
        ideal, which is what lets the five of them telescope to exactly the
        ideal rather than to within a tolerance.
    window_w:
        Power given up because the array's maximum power voltage fell outside
        ``[mppt_low, mppt_high]`` and the inverter had to hold the array at a
        window boundary instead. The failure a DC/AC ratio cannot express.
    current_limit_w:
        Power given up to the inverter's DC input current limit.
    conductor_temp_c:
        The solved conductor temperature, reported because it is an
        intermediate nobody can check otherwise.
    hours_below_window, hours_above_window, hours_over_vdc_max:
        Counts, as boolean arrays. ``hours_over_vdc_max`` is not a loss: it is
        a design fault, since the voltage in question is open-circuit voltage
        on a cold morning and the consequence is a damaged inverter rather
        than a smaller number. It is carried so that a simulation cannot
        quietly produce energy from a plant that would have failed.
    """

    ideal_w: np.ndarray
    p_dc_w: np.ndarray
    v_dc_v: np.ndarray
    i_dc_a: np.ndarray
    wiring_w: np.ndarray
    displacement_w: np.ndarray
    window_w: np.ndarray
    current_limit_w: np.ndarray
    conductor_temp_c: np.ndarray
    hours_below_window: np.ndarray
    hours_above_window: np.ndarray
    hours_over_vdc_max: np.ndarray

    def residual_w(self) -> np.ndarray:
        """``ideal - (delivered + every loss)``. Zero, to float precision."""
        return self.ideal_w - (
            self.p_dc_w
            + self.wiring_w
            + self.displacement_w
            + self.window_w
            + self.current_limit_w
        )


def external_resistance_ohm(block: ArrayBlock, conductor_temp_c: float | np.ndarray):
    """Series resistance the wiring adds at the block's DC terminals, in ohms.

    The string home runs are in parallel — one per string — so a single
    string's loop resistance appears divided by the string count. The
    combiner-to-inverter run carries the whole block and appears whole.
    """
    per_string = block.string.conductor.r_at(conductor_temp_c) * (
        block.string.loop_length_m / 1000.0
    )
    combiner = block.combiner_conductor.r_at(conductor_temp_c) * (
        2.0 * block.combiner_length_m / 1000.0
    )
    return per_string / block.strings_per_block + combiner / block.combiner_parallel_sets


def block_params(
    block: ArrayBlock,
    effective_irradiance: np.ndarray | float,
    temp_cell: np.ndarray | float,
    external_ohm: np.ndarray | float = 0.0,
) -> DiodeParams:
    """Single-diode parameters for the whole block, wiring included.

    The series-parallel transformation is exact for identical modules at
    identical conditions, and external series resistance adds onto ``R_s``
    because it enters the equation through the same ``V + I R_s`` group. So
    the composite is a single-diode device and the same solver applies.
    """
    one = calcparams_cec(block.string.module, effective_irradiance, temp_cell)
    n = float(block.string.modules_per_string)
    m = float(block.strings_per_block)

    return DiodeParams(
        photocurrent=one.photocurrent * m,
        saturation_current=one.saturation_current * m,
        resistance_series=one.resistance_series * (n / m) + np.asarray(external_ohm, float),
        resistance_shunt=one.resistance_shunt * (n / m),
        nnsvth=one.nnsvth * n,
    )


def _ideal_block_power(
    block: ArrayBlock,
    effective_irradiance: np.ndarray | float,
    temp_cell: np.ndarray | float,
) -> np.ndarray:
    """``M N P_mp``: every module at its own maximum, no wiring, no inverter."""
    one = calcparams_cec(block.string.module, effective_irradiance, temp_cell)
    _, _, p_mp = max_power_point(one)
    return p_mp * block.strings_per_block * block.string.modules_per_string


def solve_block(
    block: ArrayBlock,
    effective_irradiance: np.ndarray | float,
    temp_cell: np.ndarray | float,
    temp_air: np.ndarray | float,
    *,
    thermal_iterations: int = 2,
) -> BlockDC:
    """Solve one inverter block's DC side over a time series.

    Parameters
    ----------
    effective_irradiance, temp_cell:
        Per hour, as :mod:`plant.convert.single_diode` defines them.
    temp_air:
        Ambient, used as the base for conductor temperature.
    thermal_iterations:
        Passes of the conductor-temperature fixed point. The coupling is
        weak — resistance moves about 0.4%/K and the rise is tens of kelvin
        at most — so two passes converge to well under a watt on a megawatt
        block. One pass means the resistance is evaluated at ambient, which
        understates midday wiring loss by roughly a tenth of itself.

    Notes
    -----
    The order of the three limit cases matters and is not arbitrary. The MPPT
    window is applied first, because an inverter that cannot track does not
    get to a current limit. The current limit is applied second, to whatever
    operating point survived the window. Open-circuit voltage against
    ``vdc_max`` is checked but never used to change the answer, because the
    physical consequence is equipment damage and a model that quietly derates
    it would be reporting the output of a plant that does not exist.
    """
    ee = np.asarray(effective_irradiance, dtype=float)
    tc = np.asarray(temp_cell, dtype=float)
    ta = np.broadcast_to(np.asarray(temp_air, dtype=float), ee.shape).astype(float)

    inverter = block.inverter
    ideal = _ideal_block_power(block, ee, tc)

    # Ampacity of the block's DC path, for the conductor-heating fixed point.
    # The combiner run is the binding one: it carries every amp in the block.
    rated_a = max(block.combiner_ampacity_a, 1.0)

    conductor_temp = ta.copy()
    zeros = np.zeros_like(ee)
    v_op = i_op = p_terminal = wiring = displacement = zeros
    window_loss = limit_loss = zeros
    over_vdc_max = below = above = np.zeros(ee.shape, dtype=bool)

    for _ in range(max(1, thermal_iterations)):
        external = external_resistance_ohm(block, conductor_temp)
        params = block_params(block, ee, tc, external)

        voc = v_oc(params)
        v_mp, i_mp, p_mp = max_power_point(params)
        over_vdc_max = voc > inverter.vdc_max_v

        # Wiring loss and displacement are both measured at the array's own
        # maximum, which is the point the circuit sits at whenever nothing is
        # clamping it. Copper dissipated while a clamp holds the array
        # elsewhere is attributed to the clamp, because the clamp is what
        # moved the circuit off this point. Every term in the waterfall is
        # therefore terminal watts foregone against the same ideal, which is
        # what makes the decomposition telescope exactly.
        wiring = i_mp**2 * external
        displacement = ideal - p_mp - wiring

        # --- the MPPT window -------------------------------------------
        # Above the ceiling the inverter holds the array down at the ceiling;
        # below the floor it holds it up at the floor, which is possible at
        # all only if open-circuit voltage reaches the floor.
        reachable = voc > inverter.mppt_low_v
        below = reachable & (v_mp < inverter.mppt_low_v)
        above = v_mp > inverter.mppt_high_v

        v_op = np.where(below, inverter.mppt_low_v, v_mp)
        v_op = np.where(above, inverter.mppt_high_v, v_op)
        p_windowed = np.where(reachable, v_op * i_from_v(params, v_op), 0.0)
        p_windowed = np.maximum(p_windowed, 0.0)
        window_loss = p_mp - p_windowed

        # --- the inverter's DC current limit ----------------------------
        # Back up the curve to the voltage at which the array delivers
        # exactly the limit: exact, through the same Lambert W solver. A
        # design whose limited voltage lands above the MPPT ceiling is not
        # buildable, and the ceiling wins so the reported point stays one the
        # inverter could actually hold.
        i_windowed = np.where(reachable, i_from_v(params, v_op), 0.0)
        limited = reachable & (i_windowed > inverter.idc_max_a)
        if np.any(limited):
            v_limited = v_from_i(params, np.full_like(v_op, inverter.idc_max_a))
            v_limited = np.minimum(v_limited, inverter.mppt_high_v)
            v_op = np.where(limited, np.maximum(v_limited, v_op), v_op)

        i_op = np.where(reachable, i_from_v(params, v_op), 0.0)
        v_op = np.where(reachable, v_op, 0.0)
        p_terminal = np.maximum(v_op * i_op, 0.0)
        limit_loss = p_windowed - p_terminal

        # A block whose open-circuit voltage never reaches the MPPT floor
        # is off: no current flows, so no copper heats and nothing is
        # displaced. Charging it wiring loss would be arithmetically
        # consistent - the terms still telescope - and would read as
        # nonsense in a report, which is the kind of correctness that
        # matters to whoever has to act on the number. The whole of the
        # ideal goes to the window, because the window is why the block is
        # off.
        dark = ~reachable
        wiring = np.where(dark, 0.0, wiring)
        displacement = np.where(dark, 0.0, displacement)
        window_loss = np.where(dark, ideal, window_loss)

        # --- conductor temperature --------------------------------------
        # Heating scales with the square of loading, recomputed from the
        # current this pass produced. That is the fixed point.
        conductor_temp = ta + CONDUCTOR_RISE_AT_RATING_K * (i_op / rated_a) ** 2

    return BlockDC(
        ideal_w=ideal,
        p_dc_w=p_terminal,
        v_dc_v=v_op,
        i_dc_a=i_op,
        wiring_w=wiring,
        displacement_w=displacement,
        window_w=window_loss,
        current_limit_w=limit_loss,
        conductor_temp_c=conductor_temp,
        hours_below_window=below,
        hours_above_window=above,
        hours_over_vdc_max=over_vdc_max,
    )

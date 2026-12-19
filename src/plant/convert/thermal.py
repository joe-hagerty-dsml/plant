"""Cell temperature, which is where a few percent of annual energy lives.

A module's power falls roughly 0.35%/K above 25 C, and a module in open rack
at 1000 W/m2 runs 25-30 K above ambient. So cell temperature is worth about
10% of instantaneous output at the hours that matter most, and getting the
*model* wrong by 3 K is worth about 1% of annual energy - which is the same
order as the entire collection-system loss the plan is built to resolve.

Two models, and the distinction between them is not accuracy:

:func:`sapm_cell` is the Sandia empirical model, fitted per mounting
configuration. It is what SAM defaults to and what the CEC parameters are
usually paired with. Its wind term is an exponential, which means it is a fit
and not a heat balance, and extrapolating it to wind speeds outside the
fitting range is meaningless rather than merely imprecise.

:func:`faiman` is a lumped heat-balance model with two coefficients: a
constant loss term and a wind-proportional one. It is the IEC 61853-2
reference model and it extrapolates sensibly because it has a physical form.

**Both take wind speed at the module, not at 10 m.** Meteorological wind
speed is reported at 10 m and is typically 1.5-2x the speed at module height.
Passing a 10 m wind speed into either model directly makes the module look
better cooled than it is, which flatters summer output. Nothing here applies
that correction, because the correct exponent depends on terrain roughness -
which :mod:`plant.hazard` gets from ``hzrd``'s wind kernels, and which is the
right place for it.

**The CEC ``T_NOCT`` column is carried but not used.** SAM's NOCT model needs
an iterative solution coupled to module efficiency and the cell temperature
it is computing, and implementing it is deferred rather than approximated.
The record carries the value so that the model can be added without
re-ingesting the library.

References
----------
King, D. L., Boyson, W. E., Kratochvil, J. A. (2004). *Photovoltaic Array
Performance Model*. SAND2004-3535.

Faiman, D. (2008). "Assessing the outdoor operating temperature of
photovoltaic modules." *Progress in Photovoltaics* 16(4), 307-315.

IEC 61853-2:2016, *Photovoltaic (PV) module performance testing and energy
rating - Part 2*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SAPMThermal",
    "SAPM_MOUNTS",
    "sapm_module",
    "sapm_cell",
    "faiman",
]


@dataclass(frozen=True)
class SAPMThermal:
    """Sandia thermal coefficients for one mounting configuration.

    Parameters
    ----------
    a:
        Intercept of the module-temperature fit. More negative means better
        cooled.
    b:
        Wind coefficient, per m/s at module height.
    delta_t:
        Temperature rise from module back surface to cell at 1000 W/m2. Zero
        for an insulated-back module, where the back surface *is* at cell
        temperature because there is nowhere for the heat to go.
    """

    a: float
    b: float
    delta_t: float


#: The four configurations Sandia fitted. ``open_rack_glass_polymer`` is the
#: right default for a modern utility-scale tracker: glass front, polymer
#: backsheet, open rack. Glass-glass bifacial modules sit closer to
#: ``open_rack_glass_glass``, which runs about 1 K warmer at high irradiance.
SAPM_MOUNTS: dict[str, SAPMThermal] = {
    "open_rack_glass_glass": SAPMThermal(a=-3.47, b=-0.0594, delta_t=3.0),
    "close_mount_glass_glass": SAPMThermal(a=-2.98, b=-0.0471, delta_t=1.0),
    "open_rack_glass_polymer": SAPMThermal(a=-3.56, b=-0.075, delta_t=3.0),
    "insulated_back_glass_polymer": SAPMThermal(a=-2.81, b=-0.0455, delta_t=0.0),
}


def sapm_module(
    poa_global: np.ndarray | float,
    temp_air: np.ndarray | float,
    wind_speed: np.ndarray | float,
    mount: SAPMThermal | str = "open_rack_glass_polymer",
) -> np.ndarray:
    """Module back-surface temperature, in C.

    ``T_m = E e^{a + b W} + T_a``. Note that the irradiance here is total
    plane-of-array irradiance, *not* effective irradiance: reflection losses
    still deposit their energy in the module as heat, so the IAM correction
    that belongs in the power calculation does not belong in this one.
    """
    coefficients = SAPM_MOUNTS[mount] if isinstance(mount, str) else mount
    e = np.asarray(poa_global, dtype=float)
    ta = np.asarray(temp_air, dtype=float)
    ws = np.asarray(wind_speed, dtype=float)
    return e * np.exp(coefficients.a + coefficients.b * ws) + ta


def sapm_cell(
    poa_global: np.ndarray | float,
    temp_air: np.ndarray | float,
    wind_speed: np.ndarray | float,
    mount: SAPMThermal | str = "open_rack_glass_polymer",
    irradiance_ref: float = 1000.0,
) -> np.ndarray:
    """Cell temperature, in C.

    ``T_c = T_m + (E / E_0) ΔT``: the back-surface temperature plus the
    gradient across the module, which is taken to scale linearly with
    irradiance because the heat flux through the laminate does.
    """
    coefficients = SAPM_MOUNTS[mount] if isinstance(mount, str) else mount
    e = np.asarray(poa_global, dtype=float)
    t_module = sapm_module(poa_global, temp_air, wind_speed, coefficients)
    return t_module + (e / irradiance_ref) * coefficients.delta_t


def faiman(
    poa_global: np.ndarray | float,
    temp_air: np.ndarray | float,
    wind_speed: np.ndarray | float,
    u0: float = 25.0,
    u1: float = 6.84,
) -> np.ndarray:
    """Cell temperature from the Faiman heat balance, in C.

    ``T_c = T_a + E / (u_0 + u_1 W)``. The defaults are the IEC 61853-2
    values for a free-standing module. ``u0`` is combined radiative and
    free-convective loss; ``u1`` is forced convection.

    The useful property is the limit: as wind speed grows the temperature
    rise goes to zero like ``1/W``, which is right, whereas the SAPM
    exponential goes to zero like ``e^{bW}``, which is a fit that happens to
    be well behaved over the range it was fitted on.
    """
    e = np.asarray(poa_global, dtype=float)
    ta = np.asarray(temp_air, dtype=float)
    ws = np.asarray(wind_speed, dtype=float)
    return ta + e / (u0 + u1 * ws)

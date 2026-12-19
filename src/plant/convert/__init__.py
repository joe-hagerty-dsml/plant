"""Conversion physics: irradiance and temperature to DC power to AC power.

Four pieces, each independently checkable against ``pvlib``:

- :mod:`plant.convert.single_diode` - CEC parameters to an I-V curve.
- :mod:`plant.convert.thermal` - cell temperature.
- :mod:`plant.convert.iam` - reflection off the cover glass.
- :mod:`plant.convert.inverter` - the Sandia inverter model, with the MPPT
  window enforced rather than assumed.

Everything downstream of here - the electrical network, the losses, the
economics - is built on these four, so they are validated first and the
difference table against ``pvlib`` is published before anything else is
added. ``benchmarks/pvlib_crosscheck.py`` regenerates it; see
``docs/pvlib-crosscheck.md``.

What is *not* here yet, and is deferred deliberately rather than forgotten:
the transposition model (POA irradiance from GHI/DNI/DHI), the solar position
algorithm, tracker rotation and backtracking, spectral correction, soiling,
and snow. The resource and geometry layer is Phase 3 and takes its forcing
from ``hzrd``; see ``docs/ROADMAP.md``.
"""

from __future__ import annotations

from plant.convert.iam import ashrae, physical
from plant.convert.inverter import (
    clipping_loss_w,
    in_mppt_window,
    sandia,
    unclipped_ac_w,
)
from plant.convert.single_diode import (
    DiodeParams,
    OperatingPoint,
    calcparams_cec,
    i_from_v,
    i_sc,
    max_power_point,
    solve,
    v_from_i,
    v_oc,
)
from plant.convert.thermal import SAPM_MOUNTS, SAPMThermal, faiman, sapm_cell, sapm_module

__all__ = [
    "SAPM_MOUNTS",
    "DiodeParams",
    "OperatingPoint",
    "SAPMThermal",
    "ashrae",
    "calcparams_cec",
    "clipping_loss_w",
    "faiman",
    "i_from_v",
    "i_sc",
    "in_mppt_window",
    "max_power_point",
    "physical",
    "sandia",
    "sapm_cell",
    "sapm_module",
    "solve",
    "unclipped_ac_w",
    "v_from_i",
    "v_oc",
]

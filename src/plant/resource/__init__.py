"""Resource: from a latitude and a date to the irradiance the array sees.

The remaining half of phase 3, and the piece that turns this from a model of
a plant into a model of a plant *at a place*. Before it, the energy model took
plane-of-array irradiance as an input and nothing produced it.

- :mod:`plant.resource.solarposition` — where the sun is. Michalsky, accurate
  to 0.01° against NREL's algorithm, with the reasoning for why that is the
  right trade written down.
- :mod:`plant.resource.irradiance` — clear-sky modelling, decomposition into
  beam and diffuse, and three transposition models spanning the accuracy
  range.
- :mod:`plant.resource.tracking` — single-axis tracking with backtracking,
  cross-axis tilt and a travel limit.
- :mod:`plant.resource.site` — the entry point that composes them.

**The uncertainty is wildly unequal across the chain, and knowing that is
most of the value.** Solar position is exact to a hundredth of a degree.
Transposition is good to a few per cent. **Decomposition — global horizontal
into beam and diffuse — has 10-20% scatter on an hourly value**, because the
same global irradiance can be a clear sky with a low sun or a bright overcast
and a horizontal measurement cannot tell them apart. So
:func:`~plant.resource.site.plane_of_array` takes whatever is measured,
models only the rest, and records which is which on the result.

Every model here is checked against ``pvlib``, and the comparison found two
things worth keeping: the Perez coefficient table is a 48-number transcription
that cannot be verified by reading it, and a backtracking sign error that only
appears on cross-tilted ground.
"""

from __future__ import annotations

from plant.resource.irradiance import (
    PEREZ_COEFFICIENTS,
    airmass_kasten_young,
    angle_of_incidence,
    disc,
    erbs,
    hay_davies,
    ineichen,
    isotropic,
    perez,
    transpose,
)
from plant.resource.site import (
    ArrayGeometry,
    PlaneOfArray,
    Site,
    hourly_index,
    plane_of_array,
)
from plant.resource.solarposition import (
    SOLAR_CONSTANT,
    SolarPosition,
    equation_of_time,
    extraterrestrial_normal,
    julian_day,
    solar_position,
)
from plant.resource.tracking import (
    TrackerPosition,
    cross_axis_tilt,
    ideal_rotation,
    single_axis,
)

__all__ = [
    "PEREZ_COEFFICIENTS",
    "SOLAR_CONSTANT",
    "ArrayGeometry",
    "PlaneOfArray",
    "Site",
    "SolarPosition",
    "TrackerPosition",
    "airmass_kasten_young",
    "angle_of_incidence",
    "cross_axis_tilt",
    "disc",
    "equation_of_time",
    "erbs",
    "extraterrestrial_normal",
    "hay_davies",
    "hourly_index",
    "ideal_rotation",
    "ineichen",
    "isotropic",
    "julian_day",
    "perez",
    "plane_of_array",
    "single_axis",
    "solar_position",
    "transpose",
]

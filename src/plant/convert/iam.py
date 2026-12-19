"""Incidence angle modifier: the light that reflects off the glass.

At normal incidence a module's glass transmits about 96% of the light and
the reference measurement already accounts for it, so the modifier is 1 by
construction. Away from normal, Fresnel reflection rises - slowly to 60
degrees, then steeply - and by 80 degrees roughly half the beam is lost.

For a fixed-tilt array this is worth 2-3% of annual energy and it is
concentrated in the morning and evening hours, which is exactly when a
capture-rate calculation cares most about generation. For a single-axis
tracker it is smaller, because tracking keeps the angle of incidence low by
design, and that reduction is one of the real benefits of tracking rather
than an incidental one.

**This applies to beam irradiance.** Diffuse and ground-reflected
irradiance arrive from the whole sky dome, so their modifier is an integral
over that dome and is a single number per surface geometry, not a function of
the sun position. That integration is not implemented here; the functions
below take an angle of incidence and are for the beam component. Applying
:func:`physical` to global POA irradiance overstates the loss, because the
diffuse share - 15-25% of annual POA at a clear site, more at a cloudy one -
is not arriving at the beam's angle.

References
----------
De Soto, W., Klein, S. A., Beckman, W. A. (2006). "Improvement and validation
of a model for photovoltaic array performance." *Solar Energy* 80(1), 78-88,
Appendix (the physical model).

ASHRAE 93-1986, *Methods of Testing to Determine the Thermal Performance of
Solar Collectors* (the ``b0`` form).
"""

from __future__ import annotations

import numpy as np

__all__ = ["physical", "ashrae"]


def physical(
    aoi: np.ndarray | float,
    n: float = 1.526,
    k: float = 4.0,
    thickness_m: float = 0.002,
) -> np.ndarray:
    """IAM from Snell, Fresnel and Bouguer, normalized to normal incidence.

    Parameters
    ----------
    aoi:
        Angle of incidence in degrees.
    n:
        Refractive index of the cover. 1.526 is soda-lime glass.
    k:
        Glazing extinction coefficient, per metre. 4 m^-1 is low-iron glass.
    thickness_m:
        Cover thickness. 2 mm front glass is typical; a glass-glass bifacial
        module is 2 mm each side and the front is what matters here.

    Notes
    -----
    Three regimes, and all three are exercised in a normal year:

    - ``aoi = 0``: the Fresnel expression is ``0/0`` (both the sine and
      tangent terms vanish). The limit is finite and the value is 1 by
      normalization, so it is returned directly rather than approached.
    - ``aoi >= 90``: the surface is edge-on or back-lit. The modifier is 0,
      not a small positive number, and this case is common - it is every
      hour before sunrise, after sunset, and behind the array on a tracker
      at full rotation.
    - In between: the expression evaluates cleanly.

    The result is clipped at zero. The physical model can return a small
    negative value near 90 degrees, which is a property of the algebra
    rather than of the glass.
    """
    aoi = np.asarray(aoi, dtype=float)
    out = np.zeros(aoi.shape, dtype=float)

    interior = (aoi > 0.0) & (aoi < 90.0)
    if np.any(interior):
        theta = np.radians(aoi[interior])
        theta_r = np.arcsin(np.sin(theta) / n)  # Snell

        # Fresnel transmittance, averaged over polarizations.
        reflectance = 0.5 * (
            np.sin(theta_r - theta) ** 2 / np.sin(theta_r + theta) ** 2
            + np.tan(theta_r - theta) ** 2 / np.tan(theta_r + theta) ** 2
        )
        # Bouguer absorption along the refracted path.
        tau = np.exp(-k * thickness_m / np.cos(theta_r)) * (1.0 - reflectance)

        # The same quantity at normal incidence, which the reference
        # measurement already contains.
        tau_0 = np.exp(-k * thickness_m) * (1.0 - ((1.0 - n) / (1.0 + n)) ** 2)

        out[interior] = tau / tau_0

    out = np.where(aoi == 0.0, 1.0, out)
    return np.clip(out, 0.0, None)


def ashrae(aoi: np.ndarray | float, b0: float = 0.05) -> np.ndarray:
    """The one-parameter ASHRAE form, ``1 - b0 (sec(aoi) - 1)``.

    Cheaper than :func:`physical` and within a point of it out to 60 degrees,
    after which the secant runs away: it is 1.9 points high at 65 degrees,
    4.4 at 70 and 12.8 at 80, always in the optimistic direction. Those are
    the grazing-incidence hours, so the error is concentrated in the morning
    and evening rather than spread over the year. Clipped at zero, and zero
    beyond 90 degrees.

    Included because it is what a great deal of published work uses, so a
    comparison against that work needs it. :func:`physical` is the default
    everywhere in this package.
    """
    aoi = np.asarray(aoi, dtype=float)
    out = np.zeros(aoi.shape, dtype=float)

    interior = aoi < 90.0
    if np.any(interior):
        cos_aoi = np.cos(np.radians(aoi[interior]))
        out[interior] = 1.0 - b0 * (1.0 / cos_aoi - 1.0)

    return np.clip(out, 0.0, None)

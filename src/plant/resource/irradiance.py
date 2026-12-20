"""From a number on a pyranometer to the irradiance the array actually sees.

Three steps, and the uncertainty is wildly unequal across them — which is
worth knowing before deciding where to spend effort:

1. **Clear-sky modelling**, a few per cent, and only needed when there is no
   measurement.
2. **Decomposition**, global horizontal into beam and diffuse. The weakest
   link by a wide margin: the correlations are statistical fits with scatter
   of 15-20% on an hourly value, because the same global irradiance can be a
   clear sky with a low sun or a bright overcast and the horizontal
   measurement cannot tell them apart. If a site has measured DNI, use it;
   this module exists for the usual case where it does not.
3. **Transposition**, horizontal to the plane of the array. Three models here
   spanning the accuracy range, and the gap between the cheapest and the best
   is 3-5% of annual plane-of-array energy — larger than every collection
   loss phase 2 measured.

**The three transposition models are all kept, on purpose.** Isotropic is
wrong and is the one most published work used; Hay-Davies adds circumsolar
brightening and most of the improvement; Perez adds the horizon band and is
the industry reference. Keeping all three means a result can be compared
against older work on its own terms rather than being told it is obsolete,
and :func:`transpose` makes the choice explicit rather than defaulting
silently to the best one.

Everything here is checked against ``pvlib`` in
``benchmarks/pvlib_crosscheck.py``, which is also how the Perez coefficient
table was verified: a transcription error in a 48-number matrix is invisible
to inspection and obvious to a comparison.

References
----------
Perez, R., Ineichen, P., Seals, R., Michalsky, J., Stewart, R. (1990).
"Modeling daylight availability and irradiance components from direct and
global irradiance." *Solar Energy* 44(5), 271-289.

Erbs, D. G., Klein, S. A., Duffie, J. A. (1982). "Estimation of the diffuse
radiation fraction for hourly, daily and monthly-average global radiation."
*Solar Energy* 28(4), 293-302.

Maxwell, E. L. (1987). *A Quasi-Physical Model for Converting Hourly Global
Horizontal to Direct Normal Insolation*. SERI/TR-215-3087 (the DISC model).

Ineichen, P., Perez, R. (2002). "A new airmass independent formulation for
the Linke turbidity coefficient." *Solar Energy* 73(3), 151-157.

Hay, J. E., Davies, J. A. (1980). "Calculation of the solar radiation
incident on an inclined surface." *Proceedings of the First Canadian Solar
Radiation Data Workshop*.
"""

from __future__ import annotations

import numpy as np

from plant.resource.solarposition import extraterrestrial_normal

__all__ = [
    "angle_of_incidence",
    "airmass_kasten_young",
    "ineichen",
    "erbs",
    "disc",
    "isotropic",
    "hay_davies",
    "perez",
    "transpose",
    "PEREZ_COEFFICIENTS",
    "PEREZ_BINS",
]


def angle_of_incidence(
    surface_tilt_deg: np.ndarray,
    surface_azimuth_deg: np.ndarray,
    solar_zenith_deg: np.ndarray,
    solar_azimuth_deg: np.ndarray,
) -> np.ndarray:
    """Angle between the beam and the surface normal, in degrees.

    Uses **true** solar zenith rather than apparent: the angle of incidence
    on a surface is a geometric question and refraction bends the light, not
    the panel. Using the apparent position here is a common and small error
    that grows at low sun, which is where the incidence angle modifier is
    already doing the most work.
    """
    tilt = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    surface_azimuth = np.radians(np.asarray(surface_azimuth_deg, dtype=float))
    zenith = np.radians(np.asarray(solar_zenith_deg, dtype=float))
    solar_azimuth = np.radians(np.asarray(solar_azimuth_deg, dtype=float))

    cos_aoi = np.cos(zenith) * np.cos(tilt) + np.sin(zenith) * np.sin(tilt) * np.cos(
        solar_azimuth - surface_azimuth
    )
    return np.degrees(np.arccos(np.clip(cos_aoi, -1.0, 1.0)))


def airmass_kasten_young(apparent_zenith_deg: np.ndarray) -> np.ndarray:
    """Relative air mass, by Kasten and Young.

    Takes **apparent** zenith, unlike :func:`angle_of_incidence`: the path
    length through the atmosphere follows the refracted ray, which is the
    whole point of the quantity. The two functions wanting different zenith
    conventions is not an inconsistency, and it is the sort of thing that
    gets silently unified by someone tidying up.

    Infinite below the horizon rather than large, so that a night hour fails
    loudly in anything that uses it rather than producing a small number.
    """
    zenith = np.asarray(apparent_zenith_deg, dtype=float)
    out = np.full(zenith.shape, np.inf)
    up = zenith < 90.0
    if np.any(up):
        z = zenith[up]
        out[up] = 1.0 / (
            np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364
        )
    return out


def ineichen(
    apparent_zenith_deg: np.ndarray,
    day_of_year: np.ndarray,
    *,
    linke_turbidity: float | np.ndarray = 3.0,
    altitude_m: float = 0.0,
    pressure_pa: float | None = None,
    perez_enhancement: bool = True,
) -> dict[str, np.ndarray]:
    """Clear-sky GHI, DNI and DHI by Ineichen and Perez.

    Parameters
    ----------
    linke_turbidity:
        How much the atmosphere attenuates beyond a clean dry one. 2 is a
        high desert, 3-4 a temperate site, 6 or more an industrial or humid
        one. It is the model's only free parameter and carries most of its
        uncertainty; climatological monthly maps exist and a single annual
        value is the usual compromise.
    altitude_m:
        Site elevation, which thins the atmosphere and matters: the
        correction is worth about 10% of clear-sky GHI at 2,000 m. Also sets
        the default station pressure, since the air mass this model wants is
        the absolute one.
    pressure_pa:
        Station pressure, for the absolute air mass. Defaults to the
        barometric value at ``altitude_m``.
    perez_enhancement:
        Whether to apply the ``exp(0.01 m^1.8)`` term.

        **This is a real disagreement in the literature and the default
        here differs from pvlib's.** The term appears in the published
        Ineichen-Perez formulation, and pvlib made it opt-in after finding
        it produces unphysical results at high air mass (pvlib issue #435).
        Both positions are defensible: the term is in the paper, and the
        paper was not fitted at the air masses where it misbehaves.

        The default here is ``True``, meaning *the published model*, because
        a library that silently departs from the reference it cites is
        harder to check than one that follows it and says where the
        disagreement is. Set it ``False`` to reproduce pvlib. The difference
        is about 2.5% of clear-sky GHI at a mid-latitude site and grows with
        air mass, so it is not a rounding question.
    """
    zenith = np.asarray(apparent_zenith_deg, dtype=float)
    cos_zenith = np.maximum(np.cos(np.radians(zenith)), 0.0)
    # Absolute rather than relative air mass: the model's coefficients were
    # fitted against the pressure-corrected quantity, and at 2,000 m the
    # difference is a fifth of the air mass.
    if pressure_pa is None:
        pressure_pa = 101325.0 * (1.0 - 2.25577e-5 * altitude_m) ** 5.25588
    air_mass = airmass_kasten_young(zenith) * (pressure_pa / 101325.0)
    # Infinite air mass is the sun below the horizon. Replaced by zero here
    # and the result masked at the end, rather than carried through the
    # exponentials where it would produce warnings for half of every year.
    finite_air_mass = np.where(np.isfinite(air_mass), air_mass, 0.0)
    extraterrestrial = np.broadcast_to(
        extraterrestrial_normal(day_of_year), np.shape(zenith)
    )
    turbidity = np.asarray(linke_turbidity, dtype=float)

    fh1 = np.exp(-altitude_m / 8000.0)
    fh2 = np.exp(-altitude_m / 1250.0)
    cg1 = 5.09e-5 * altitude_m + 0.868
    cg2 = 3.92e-5 * altitude_m + 0.0387

    ghi = (
        cg1
        * extraterrestrial
        * cos_zenith
        * np.exp(-cg2 * finite_air_mass * (fh1 + fh2 * (turbidity - 1.0)))
    )
    if perez_enhancement:
        ghi = ghi * np.exp(0.01 * finite_air_mass**1.8)
    ghi = np.where(np.isfinite(air_mass), np.maximum(ghi, 0.0), 0.0)

    dni = (0.664 + 0.163 / fh1) * extraterrestrial * np.exp(
        -0.09 * finite_air_mass * (turbidity - 1.0)
    )
    # The beam cannot deliver more to a horizontal surface than the global.
    with np.errstate(divide="ignore", invalid="ignore"):
        ceiling = np.where(cos_zenith > 0, ghi / np.maximum(cos_zenith, 1e-6), 0.0)
    dni = np.where(np.isfinite(air_mass), np.clip(dni, 0.0, ceiling), 0.0)

    return {"ghi": ghi, "dni": dni, "dhi": np.maximum(ghi - dni * cos_zenith, 0.0)}


def erbs(
    ghi: np.ndarray, zenith_deg: np.ndarray, day_of_year: np.ndarray
) -> dict[str, np.ndarray]:
    """Decompose GHI into DNI and DHI by the Erbs correlation.

    The simplest defensible decomposition and the one with the widest
    scatter: a piecewise polynomial in the clearness index, fitted to four
    US stations in 1982. Its errors are not random — it systematically
    overestimates diffuse under broken cloud, which is the condition that
    produces the most energy variance — so a study whose conclusion turns on
    the diffuse fraction should use :func:`disc` or measured data.
    """
    ghi = np.asarray(ghi, dtype=float)
    zenith = np.asarray(zenith_deg, dtype=float)
    cos_zenith = np.maximum(np.cos(np.radians(zenith)), 0.0)
    extraterrestrial = extraterrestrial_normal(day_of_year) * cos_zenith

    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(extraterrestrial > 0, ghi / extraterrestrial, 0.0)
    kt = np.clip(kt, 0.0, 1.0)

    diffuse_fraction = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(
            kt <= 0.80,
            0.9511
            - 0.1604 * kt
            + 4.388 * kt**2
            - 16.638 * kt**3
            + 12.336 * kt**4,
            0.165,
        ),
    )
    dhi = ghi * diffuse_fraction
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = np.where(cos_zenith > 0, (ghi - dhi) / np.maximum(cos_zenith, 1e-6), 0.0)
    return {
        "dni": np.clip(dni, 0.0, 1400.0),
        "dhi": np.maximum(dhi, 0.0),
        "kt": kt,
    }


def disc(
    ghi: np.ndarray,
    apparent_zenith_deg: np.ndarray,
    day_of_year: np.ndarray,
    *,
    pressure_pa: float = 101325.0,
    max_airmass: float = 12.0,
) -> dict[str, np.ndarray]:
    """Decompose by DISC, which is quasi-physical rather than a pure fit.

    Maxwell's model predicts the *ratio of actual to clear-sky beam
    transmittance* rather than the diffuse fraction directly, which is why it
    behaves better than Erbs at high air mass: it knows that a low sun
    attenuates the beam for a reason rather than just correlating with it.

    Still a correlation, still has 10-15% scatter on an hourly value, and
    still no substitute for a measurement.

    ``max_airmass`` clips the air mass the polynomials see. Maxwell fitted
    them over a limited range and the quartic in air mass diverges outside
    it, so a sun two degrees above the horizon otherwise produces a beam
    irradiance from a polynomial extrapolated well past its data. 12 is
    pvlib's value and is the air mass at about 4.8 degrees of elevation.
    """
    ghi = np.asarray(ghi, dtype=float)
    zenith = np.asarray(apparent_zenith_deg, dtype=float)
    cos_zenith = np.maximum(np.cos(np.radians(zenith)), 0.0)
    extraterrestrial = extraterrestrial_normal(day_of_year)

    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(
            extraterrestrial * cos_zenith > 0,
            ghi / (extraterrestrial * cos_zenith),
            0.0,
        )
    kt = np.clip(kt, 0.0, 1.0)

    air_mass = airmass_kasten_young(zenith) * (pressure_pa / 101325.0)
    air_mass = np.where(np.isfinite(air_mass), np.minimum(air_mass, max_airmass), 0.0)

    # Maxwell's piecewise coefficients for the clear-sky transmittance ratio.
    low = kt <= 0.6
    a = np.where(
        low,
        0.512 - 1.560 * kt + 2.286 * kt**2 - 2.222 * kt**3,
        -5.743 + 21.77 * kt - 27.49 * kt**2 + 11.56 * kt**3,
    )
    b = np.where(
        low,
        0.370 + 0.962 * kt,
        41.40 - 118.5 * kt + 66.05 * kt**2 + 31.90 * kt**3,
    )
    c = np.where(
        low,
        -0.280 + 0.932 * kt - 2.048 * kt**2,
        -47.01 + 184.2 * kt - 222.0 * kt**2 + 73.81 * kt**3,
    )

    delta_kn = a + b * np.exp(c * air_mass)
    knc = (
        0.866
        - 0.122 * air_mass
        + 0.0121 * air_mass**2
        - 0.000653 * air_mass**3
        + 0.000014 * air_mass**4
    )
    kn = np.maximum(knc - delta_kn, 0.0)
    dni = np.where((kt > 0.0) & (cos_zenith > 0.0), kn * extraterrestrial, 0.0)
    dni = np.clip(dni, 0.0, 1400.0)
    return {
        "dni": dni,
        "dhi": np.maximum(ghi - dni * cos_zenith, 0.0),
        "kt": kt,
    }


# --------------------------------------------------------------------------
# Transposition
# --------------------------------------------------------------------------


def _ground_reflected(
    ghi: np.ndarray, surface_tilt_deg: np.ndarray, albedo: float
) -> np.ndarray:
    tilt = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    return np.asarray(ghi, dtype=float) * albedo * (1.0 - np.cos(tilt)) / 2.0


def isotropic(
    surface_tilt_deg: np.ndarray, dhi: np.ndarray
) -> np.ndarray:
    """Sky diffuse assuming the sky is uniformly bright.

    It is not: the sky is brighter near the sun and near the horizon. The
    model therefore understates plane-of-array diffuse on clear days by
    several per cent and is kept because a great deal of published work used
    it, so reproducing that work needs it.
    """
    tilt = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    return np.asarray(dhi, dtype=float) * (1.0 + np.cos(tilt)) / 2.0


def hay_davies(
    surface_tilt_deg: np.ndarray,
    dhi: np.ndarray,
    dni: np.ndarray,
    aoi_deg: np.ndarray,
    zenith_deg: np.ndarray,
    day_of_year: np.ndarray,
) -> np.ndarray:
    """Sky diffuse with circumsolar brightening, by Hay and Davies.

    Splits the diffuse into a circumsolar part that follows the beam and an
    isotropic remainder, with the split set by the anisotropy index — the
    beam's share of the extraterrestrial. Captures most of the improvement
    over isotropic for a fraction of the complexity of Perez, and has no
    horizon-brightening term, which is where the rest of the gap is.
    """
    tilt = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    dhi = np.asarray(dhi, dtype=float)
    dni = np.asarray(dni, dtype=float)
    extraterrestrial = extraterrestrial_normal(day_of_year)

    anisotropy = np.clip(dni / np.maximum(extraterrestrial, 1e-6), 0.0, 1.0)
    cos_aoi = np.maximum(np.cos(np.radians(np.asarray(aoi_deg, dtype=float))), 0.0)
    cos_zenith = np.maximum(np.cos(np.radians(np.asarray(zenith_deg, dtype=float))), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cos_zenith > 0.0, cos_aoi / np.maximum(cos_zenith, 1e-6), 0.0)

    return dhi * (
        anisotropy * ratio + (1.0 - anisotropy) * (1.0 + np.cos(tilt)) / 2.0
    )


#: Upper edges of the Perez sky-clearness bins.
PEREZ_BINS = (1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2)

#: Perez 1990 all-sites composite coefficients, one row per clearness bin:
#: ``F11, F12, F13, F21, F22, F23``. A 48-number transcription that cannot be
#: checked by reading it, which is why the cross-check against pvlib exists.
PEREZ_COEFFICIENTS = np.array(
    [
        [-0.008, 0.588, -0.062, -0.060, 0.072, -0.022],
        [0.130, 0.683, -0.151, -0.019, 0.066, -0.029],
        [0.330, 0.487, -0.221, 0.055, -0.064, -0.026],
        [0.568, 0.187, -0.295, 0.109, -0.152, -0.014],
        [0.873, -0.392, -0.362, 0.226, -0.462, 0.001],
        [1.132, -1.237, -0.412, 0.288, -0.823, 0.056],
        [1.060, -1.600, -0.359, 0.264, -1.127, 0.131],
        [0.678, -0.327, -0.250, 0.156, -1.377, 0.251],
    ]
)


def perez(
    surface_tilt_deg: np.ndarray,
    dhi: np.ndarray,
    dni: np.ndarray,
    aoi_deg: np.ndarray,
    apparent_zenith_deg: np.ndarray,
    day_of_year: np.ndarray,
) -> np.ndarray:
    """Sky diffuse by Perez, the industry reference.

    Three components — isotropic background, a circumsolar disc and a horizon
    band — with the weights read from an empirical table indexed by sky
    clearness and brightness. The horizon band is what Hay-Davies lacks and
    is worth 1-2% of annual plane-of-array energy on a tilted surface.

    The coefficient table is the all-sites composite from the 1990 paper.
    Site-specific tables exist and do slightly better where they apply; the
    composite is what every comparison in the literature uses.
    """
    tilt = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    dhi = np.asarray(dhi, dtype=float)
    dni = np.asarray(dni, dtype=float)
    zenith = np.asarray(apparent_zenith_deg, dtype=float)
    zenith_rad = np.radians(zenith)

    air_mass = airmass_kasten_young(zenith)
    air_mass = np.where(np.isfinite(air_mass), air_mass, 0.0)
    extraterrestrial = extraterrestrial_normal(day_of_year)

    # Sky clearness: how much beam there is relative to diffuse, corrected
    # for the sun's height.
    kappa = 1.041
    with np.errstate(divide="ignore", invalid="ignore"):
        clearness = np.where(
            dhi > 0,
            ((dhi + dni) / dhi + kappa * zenith_rad**3) / (1.0 + kappa * zenith_rad**3),
            1.0,
        )
    # Sky brightness: how bright the diffuse is for the path length.
    with np.errstate(divide="ignore", invalid="ignore"):
        brightness = np.where(
            extraterrestrial > 0, dhi * air_mass / extraterrestrial, 0.0
        )

    bin_index = np.digitize(clearness, PEREZ_BINS)
    coefficients = PEREZ_COEFFICIENTS[np.clip(bin_index, 0, 7)]

    f1 = np.maximum(
        coefficients[..., 0]
        + coefficients[..., 1] * brightness
        + coefficients[..., 2] * zenith_rad,
        0.0,
    )
    f2 = (
        coefficients[..., 3]
        + coefficients[..., 4] * brightness
        + coefficients[..., 5] * zenith_rad
    )

    cos_aoi = np.maximum(np.cos(np.radians(np.asarray(aoi_deg, dtype=float))), 0.0)
    # The circumsolar term is normalised by the sun's height, floored at 85
    # degrees so a sun on the horizon does not divide by zero.
    b = np.maximum(np.cos(zenith_rad), np.cos(np.radians(85.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        circumsolar = np.where(b > 0, cos_aoi / b, 0.0)

    sky = dhi * (
        (1.0 - f1) * (1.0 + np.cos(tilt)) / 2.0
        + f1 * circumsolar
        + f2 * np.sin(tilt)
    )
    return np.maximum(sky, 0.0)


def transpose(
    model: str,
    *,
    surface_tilt_deg: np.ndarray,
    surface_azimuth_deg: np.ndarray,
    solar_zenith_deg: np.ndarray,
    apparent_zenith_deg: np.ndarray,
    solar_azimuth_deg: np.ndarray,
    ghi: np.ndarray,
    dni: np.ndarray,
    dhi: np.ndarray,
    day_of_year: np.ndarray,
    albedo: float = 0.2,
) -> dict[str, np.ndarray]:
    """Plane-of-array irradiance, split into its three components.

    Returns the beam, sky-diffuse and ground-reflected parts separately as
    well as the total, because the incidence angle modifier applies to the
    beam and not to the other two — and applying it to the total is a
    mistake worth a per cent of annual energy that
    :mod:`plant.convert.iam` warns about and cannot prevent on its own.

    ``model`` is required. There is no default, because the choice between
    isotropic and Perez is worth 3-5% of annual plane-of-array energy and
    should appear in the calling code where a reader will see it.
    """
    aoi = angle_of_incidence(
        surface_tilt_deg, surface_azimuth_deg, solar_zenith_deg, solar_azimuth_deg
    )
    beam = np.asarray(dni, dtype=float) * np.maximum(
        np.cos(np.radians(aoi)), 0.0
    )

    if model == "isotropic":
        sky = isotropic(surface_tilt_deg, dhi)
    elif model == "haydavies":
        sky = hay_davies(
            surface_tilt_deg, dhi, dni, aoi, solar_zenith_deg, day_of_year
        )
    elif model == "perez":
        sky = perez(
            surface_tilt_deg, dhi, dni, aoi, apparent_zenith_deg, day_of_year
        )
    else:
        raise ValueError(
            f"unknown transposition model {model!r}; known: isotropic, "
            "haydavies, perez. There is no default because the choice is "
            "worth 3-5% of annual plane-of-array energy."
        )

    ground = _ground_reflected(ghi, surface_tilt_deg, albedo)
    return {
        "poa_global": beam + sky + ground,
        "poa_direct": beam,
        "poa_sky_diffuse": sky,
        "poa_ground_diffuse": ground,
        "aoi": aoi,
    }

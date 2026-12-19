"""A clear-sky year from solar geometry, so the benchmark has a resource.

Phase 3 is what will produce plane-of-array irradiance from a reanalysis and a
site. Until it exists the electrical benchmark still needs something to run on,
and the honest options are a measured file nobody else can reproduce or a
standard analytic chain. This is the second one, written out so every step is
visible and checkable:

1. **Solar position** from the day angle and the hour angle — declination by
   Cooper's equation, zenith from the spherical law of cosines.
2. **Clear-sky global horizontal** from Haurwitz, which is one line and is
   within a few per cent of far more elaborate models on clear days.
3. **The diffuse fraction** from the Erbs correlation on the clearness index.
4. **Transposition** to a fixed tilt by the isotropic sky model, which
   understates plane-of-array irradiance by a few per cent relative to Perez
   because it ignores circumsolar brightening.
5. **Air temperature** from a seasonal sinusoid plus a diurnal one that lags
   solar noon.

**It is a clear-sky year, which is not a weather year.** There are no clouds,
so annual energy is far too high and the hours at high loading are far too
many. For the quantity the benchmark is validating — the *fraction* of
generation lost in the collection system — that bias runs in the conservative
direction: ``I²R`` losses grow with the square of loading, so a year spent at
high output exaggerates their share. A collection loss that lands inside the
published range on a clear-sky year will land at or below it on a real one.

Nothing here belongs in the package. It lives in ``benchmarks/`` because it
is scaffolding for a validation run, and shipping it inside
:mod:`plant.resource` would make it look like the answer to a question phase 3
has not been asked yet.

References
----------
Cooper, P. I. (1969). "The absorption of radiation in solar stills."
*Solar Energy* 12(3), 333-346.

Haurwitz, B. (1945). "Insolation in relation to cloudiness and cloud density."
*Journal of Meteorology* 2(3), 154-166.

Erbs, D. G., Klein, S. A., Duffie, J. A. (1982). "Estimation of the diffuse
radiation fraction for hourly, daily and monthly-average global radiation."
*Solar Energy* 28(4), 293-302.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Site", "clear_sky_year", "dry_climate_precipitation"]

SOLAR_CONSTANT = 1367.0


@dataclass(frozen=True)
class Site:
    """Where the plant is, and what the array is pointed at.

    Parameters
    ----------
    latitude_deg:
        Positive north. 33.4 is Phoenix, which is where the reference plant
        is nominally sited.
    tilt_deg, azimuth_deg:
        Fixed-tilt geometry. A tilt near the latitude maximizes annual
        energy; utility-scale fixed-tilt plants usually sit below that to
        cut racking cost and land use. 180 degrees is due south.
    albedo:
        Ground reflectance. 0.2 is the conventional default for grass and
        soil; desert caliche runs higher and matters for a bifacial module,
        whose rear-side gain this chain does not model at all.
    temp_mean_c, temp_annual_swing_c, temp_daily_swing_c:
        A seasonal sinusoid peaking in mid-July and a diurnal one peaking
        three hours after solar noon.
    wind_speed_ms:
        Constant, at module height. A real site's wind has a diurnal cycle
        that correlates with the hours the array is hottest, so a constant
        understates the cooling exactly when it matters.
    """

    latitude_deg: float = 33.4
    tilt_deg: float = 25.0
    azimuth_deg: float = 180.0
    albedo: float = 0.2
    temp_mean_c: float = 23.0
    temp_annual_swing_c: float = 13.0
    temp_daily_swing_c: float = 9.0
    wind_speed_ms: float = 1.6


def clear_sky_year(site: Site = Site(), *, interval_hours: float = 1.0):
    """Return ``(poa_global, aoi_deg, temp_air, wind_speed)`` for one year.

    Hour-ending local solar time, no daylight saving, no leap day. The
    arrays are ``8760 / interval_hours`` long.
    """
    steps = int(round(8760 / interval_hours))
    # Mid-interval, so a one-hour step samples the middle of the hour rather
    # than its edge. On a sunrise interval the difference is the whole
    # interval's irradiance.
    hours = (np.arange(steps) + 0.5) * interval_hours
    day_of_year = hours / 24.0
    solar_hour = hours % 24.0

    latitude = np.radians(site.latitude_deg)
    declination = np.radians(23.45) * np.sin(
        2.0 * np.pi * (284.0 + day_of_year) / 365.0
    )
    hour_angle = np.radians(15.0 * (solar_hour - 12.0))

    cos_zenith = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    cos_zenith = np.clip(cos_zenith, 0.0, 1.0)
    daylight = cos_zenith > 0.0

    # Haurwitz clear-sky global horizontal.
    with np.errstate(divide="ignore", over="ignore"):
        ghi = np.where(
            daylight,
            1098.0 * cos_zenith * np.exp(-0.059 / np.maximum(cos_zenith, 1e-6)),
            0.0,
        )

    # Extraterrestrial horizontal, for the clearness index.
    eccentricity = 1.0 + 0.033 * np.cos(2.0 * np.pi * day_of_year / 365.0)
    extraterrestrial = SOLAR_CONSTANT * eccentricity * cos_zenith
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(extraterrestrial > 0.0, ghi / extraterrestrial, 0.0)
    kt = np.clip(kt, 0.0, 1.0)

    # Erbs: the diffuse fraction as a piecewise polynomial in the clearness
    # index. Clear skies sit in the third branch, where the fraction floors
    # out near 0.165.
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
        dni = np.where(cos_zenith > 0.0, (ghi - dhi) / np.maximum(cos_zenith, 1e-6), 0.0)
    dni = np.clip(dni, 0.0, SOLAR_CONSTANT)

    # Angle of incidence on the fixed tilt.
    tilt = np.radians(site.tilt_deg)
    surface_azimuth = np.radians(site.azimuth_deg)
    zenith = np.arccos(cos_zenith)
    # Solar azimuth, by the Duffie and Beckman form: the magnitude from an
    # arccos and the east-west sense from the sign of the hour angle. The
    # arctan2 form is shorter and its sign convention is easy to get
    # backwards, which puts the afternoon sun in the east and quietly
    # inflates the incidence angle all year.
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_gamma = (cos_zenith * np.sin(latitude) - np.sin(declination)) / np.maximum(
            np.sin(zenith) * np.cos(latitude), 1e-9
        )
    gamma_from_south = np.sign(hour_angle) * np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    solar_azimuth = np.pi + gamma_from_south  # north-referenced, clockwise

    cos_aoi = cos_zenith * np.cos(tilt) + np.sin(zenith) * np.sin(tilt) * np.cos(
        solar_azimuth - surface_azimuth
    )
    cos_aoi = np.clip(cos_aoi, -1.0, 1.0)

    # Isotropic sky transposition.
    beam = dni * np.maximum(cos_aoi, 0.0)
    sky_diffuse = dhi * (1.0 + np.cos(tilt)) / 2.0
    ground = ghi * site.albedo * (1.0 - np.cos(tilt)) / 2.0
    poa = np.where(daylight, beam + sky_diffuse + ground, 0.0)

    aoi_deg = np.degrees(np.arccos(cos_aoi))
    aoi_deg = np.where(daylight, aoi_deg, 90.0)

    seasonal = site.temp_mean_c - site.temp_annual_swing_c * np.cos(
        2.0 * np.pi * (day_of_year - 196.0) / 365.0
    )
    diurnal = site.temp_daily_swing_c * np.sin(
        2.0 * np.pi * (solar_hour - 9.0) / 24.0
    )
    temp_air = seasonal + diurnal

    wind = np.full(steps, site.wind_speed_ms)
    return poa, aoi_deg, temp_air, wind


def dry_climate_precipitation(
    *,
    annual_mm: float = 190.0,
    monsoon_days: tuple[int, ...] = (196, 203, 210, 217, 224, 231, 238),
    winter_days: tuple[int, ...] = (15, 36, 57, 78, 345, 360),
    small_event_days: tuple[int, ...] = (100, 120, 140, 280, 300),
    interval_hours: float = 1.0,
) -> np.ndarray:
    """A deterministic daily rainfall record for a southwest desert site.

    One year, 365 daily totals. Phoenix averages roughly 190 mm a year in two
    seasons: a July-September monsoon of a few heavy convective days and a
    winter frontal season of longer, gentler events. The pattern below is
    that shape written down, not a stochastic draw — the benchmark it feeds
    is about the *mechanism* linking rainfall to soiling, and a random series
    would make the result unreproducible for no gain.

    ``small_event_days`` carry 3 mm each, below the 6 mm cleaning threshold
    the soiling model uses. They are in the series on purpose: a model that
    cleaned on any rain at all would wash the array five extra times a year
    and understate soiling by roughly a third, and a reader should be able to
    see that the series contains events that do not clean.

    Real forcing comes from ``hzrd``, and when it does this function should
    be deleted rather than kept as a fallback.
    """
    per_day = max(1, int(round(24 / interval_hours)))
    daily = np.zeros(365)
    daily[list(small_event_days)] = 3.0
    remaining = annual_mm - daily.sum()
    # Two thirds of what is left in the monsoon, a third in winter, which is
    # roughly the observed split.
    monsoon = np.array(monsoon_days)
    winter = np.array(winter_days)
    daily[monsoon] += (2.0 / 3.0) * remaining / monsoon.size
    daily[winter] += (1.0 / 3.0) * remaining / winter.size
    del per_day
    return daily

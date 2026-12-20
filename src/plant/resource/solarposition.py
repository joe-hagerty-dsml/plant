"""Where the sun is, which everything else in the resource chain needs.

Solar position is the one calculation in this package with a *known right
answer*. The NREL solar position algorithm is accurate to ±0.0003° over
2000 BC to 6000 AD, pvlib implements it, and anything written here can be
checked against it rather than argued about. So the question is not whether
to be accurate but how much accuracy is worth paying for.

**This implements Michalsky, which is accurate to about 0.01°, and says why
that is enough.** The chain downstream of solar position is a clear-sky model
with a few per cent of uncertainty, a decomposition correlation with ten, and
a transposition model with five. A 0.01° position error propagates to roughly
0.02% of plane-of-array irradiance at normal incidence and under 0.3% at an
80° angle of incidence, which is two orders of magnitude below the next term
in the chain. Spending forty times the arithmetic to remove it would be
precision theatre.

Where it is *not* enough, and the module says so rather than leaving it to be
discovered: sunrise and sunset timing for a concentrating plant's start-up
sequence, heliostat aiming, and anything involving the solar disc rather than
its centre. Those want the full algorithm, and
``benchmarks/pvlib_crosscheck.py`` publishes the difference so a reader can
decide.

**Refraction is applied and is larger than the algorithm's own error.** At
the horizon atmospheric refraction lifts the apparent sun by about 0.57°,
which is fifty times the position error and is why apparent elevation and
true elevation are returned separately. A model that silently returns one
when the caller wanted the other is wrong by more than the algorithm it was
worth arguing about.

References
----------
Michalsky, J. J. (1988). "The Astronomical Almanac's algorithm for
approximate solar position (1950-2050)." *Solar Energy* 40(3), 227-235.

Reda, I., Andreas, A. (2004). "Solar position algorithm for solar radiation
applications." *Solar Energy* 76(5), 577-589. NREL/TP-560-34302 — the
reference this is checked against.

Bennett, G. G. (1982). "The calculation of astronomical refraction in marine
navigation." *Journal of Navigation* 35(2), 255-259.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SolarPosition",
    "julian_day",
    "solar_position",
    "equation_of_time",
    "extraterrestrial_normal",
    "SOLAR_CONSTANT",
]

#: Solar constant, W/m2. The 2015 IAU-endorsed value; older work uses 1367
#: and the difference is 0.1%, which matters to nobody here but is worth
#: being explicit about since it scales every clear-sky number.
SOLAR_CONSTANT = 1361.0

_UNIX_EPOCH_JD = 2440587.5


@dataclass(frozen=True)
class SolarPosition:
    """Where the sun is, in the two conventions that both get used.

    Parameters
    ----------
    zenith, elevation:
        **True** geometric position, no refraction. What a geometry
        calculation wants — the angle of incidence on a surface is a
        geometric question and the atmosphere does not bend the surface.
    apparent_zenith, apparent_elevation:
        What an observer sees, refraction included. What an air-mass
        calculation wants, because the path length through the atmosphere
        follows the apparent position, and what a sunrise time wants.
    azimuth:
        Degrees clockwise from north. 180 is due south in the northern
        hemisphere.
    declination, hour_angle, equation_of_time_min:
        Carried because they are the intermediate quantities every other
        model in the chain asks for, and recomputing them from the result
        is both wasteful and a chance to use a different convention by
        accident.
    """

    zenith: np.ndarray
    elevation: np.ndarray
    apparent_zenith: np.ndarray
    apparent_elevation: np.ndarray
    azimuth: np.ndarray
    declination: np.ndarray
    hour_angle: np.ndarray
    equation_of_time_min: np.ndarray

    @property
    def is_up(self) -> np.ndarray:
        """Whether the sun is above the horizon, by apparent elevation.

        Apparent rather than true, because that is what "sunrise" means:
        the disc appears before it geometrically rises, by about four
        minutes at mid latitudes.
        """
        return self.apparent_elevation > 0.0

    @property
    def cos_zenith(self) -> np.ndarray:
        """Clipped at zero. A negative cosine is the sun below the horizon,
        and letting it through produces negative irradiance several steps
        later where its origin is no longer obvious."""
        return np.maximum(np.cos(np.radians(self.zenith)), 0.0)


def julian_day(when: np.ndarray) -> np.ndarray:
    """Julian day from ``datetime64``, in UTC.

    Takes ``datetime64`` rather than a naive datetime or an hour index
    because the alternative is a timezone bug. Every solar position error
    larger than this module's own accuracy is a timezone error, and the type
    is the only part of the interface that can refuse one.
    """
    when = np.asarray(when)
    if not np.issubdtype(when.dtype, np.datetime64):
        raise TypeError(
            f"solar position needs datetime64 in UTC, not {when.dtype}. Every "
            "position error larger than this module's own accuracy is a "
            "timezone error, and the dtype is what refuses one."
        )
    seconds = (when.astype("datetime64[ns]") - np.datetime64("1970-01-01T00:00:00"))
    return seconds.astype("float64") / 86_400e9 + _UNIX_EPOCH_JD


def equation_of_time(day_angle_rad: np.ndarray) -> np.ndarray:
    """Equation of time in minutes, by the Spencer Fourier series.

    The difference between apparent and mean solar time, which runs from
    about -14 to +16 minutes over a year. Carried as a public function
    because a plant's own clock runs on mean time and its irradiance runs on
    apparent time, and the sixteen minutes between them is a quarter of an
    hourly interval.
    """
    b = day_angle_rad
    return 229.18 * (
        0.000075
        + 0.001868 * np.cos(b)
        - 0.032077 * np.sin(b)
        - 0.014615 * np.cos(2 * b)
        - 0.040849 * np.sin(2 * b)
    )


def extraterrestrial_normal(day_of_year: np.ndarray) -> np.ndarray:
    """Irradiance on a surface normal to the beam, outside the atmosphere.

    Varies by ±3.3% over the year with the earth-sun distance, which is
    larger than most of the modelling terms downstream and is routinely left
    out of back-of-envelope work.
    """
    b = 2.0 * np.pi * (np.asarray(day_of_year, dtype=float) - 1.0) / 365.0
    # Spencer's series for the inverse-square correction.
    return SOLAR_CONSTANT * (
        1.00011
        + 0.034221 * np.cos(b)
        + 0.001280 * np.sin(b)
        + 0.000719 * np.cos(2 * b)
        + 0.000077 * np.sin(2 * b)
    )


def _refraction_deg(true_elevation_deg: np.ndarray, pressure_pa: float, temp_c: float):
    """Bennett's refraction formula, with the pressure and temperature terms.

    Zero below about -1° of elevation: the formula is a fit to observations
    of a visible sun and continuing it into the ground produces a correction
    to a position nobody can see.
    """
    elevation = np.asarray(true_elevation_deg, dtype=float)
    refraction = np.zeros_like(elevation)
    visible = elevation > -1.0
    if np.any(visible):
        e = elevation[visible]
        arcminutes = 1.02 / np.tan(np.radians(e + 10.3 / (e + 5.11)))
        # Standard-atmosphere scaling: denser, colder air bends more.
        scale = (pressure_pa / 101325.0) * (283.0 / (273.0 + temp_c))
        refraction[visible] = arcminutes * scale / 60.0
    return refraction


def solar_position(
    when: np.ndarray,
    latitude_deg: float,
    longitude_deg: float,
    *,
    pressure_pa: float = 101325.0,
    temperature_c: float = 12.0,
) -> SolarPosition:
    """Solar position by the Michalsky algorithm, refraction included.

    Parameters
    ----------
    when:
        ``datetime64`` in **UTC**. Not local time, and not naive.
    latitude_deg, longitude_deg:
        Degrees, north and east positive.
    pressure_pa, temperature_c:
        Site conditions, for the refraction correction. The defaults are a
        standard atmosphere at a temperate site; at 2,000 m the pressure
        term alone changes refraction at the horizon by about 20%, which
        matters for sunrise timing and for nothing else.

    Notes
    -----
    Accurate to about 0.01° over 1950-2050, against the NREL algorithm's
    0.0003°. See the module docstring for why that is the right trade here
    and where it is not.
    """
    jd = julian_day(when)
    n = jd - 2451545.0

    # Mean longitude and mean anomaly, degrees.
    mean_longitude = np.mod(280.460 + 0.9856474 * n, 360.0)
    mean_anomaly = np.radians(np.mod(357.528 + 0.9856003 * n, 360.0))

    # Ecliptic longitude: the mean longitude plus the equation of centre.
    ecliptic = np.radians(
        mean_longitude
        + 1.915 * np.sin(mean_anomaly)
        + 0.020 * np.sin(2.0 * mean_anomaly)
    )
    obliquity = np.radians(23.439 - 0.0000004 * n)

    right_ascension = np.arctan2(
        np.cos(obliquity) * np.sin(ecliptic), np.cos(ecliptic)
    )
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic))

    # Greenwich mean sidereal time, hours, then local.
    utc_hours = np.mod(jd - 0.5, 1.0) * 24.0
    gmst = np.mod(6.697375 + 0.0657098242 * n + utc_hours, 24.0)
    lmst = np.mod(gmst + longitude_deg / 15.0, 24.0)

    hour_angle = np.radians(
        np.mod(lmst * 15.0 - np.degrees(right_ascension) + 180.0, 360.0) - 180.0
    )

    latitude = np.radians(latitude_deg)
    sin_elevation = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    elevation = np.degrees(np.arcsin(np.clip(sin_elevation, -1.0, 1.0)))

    # Azimuth from the sine and cosine, so the quadrant is never ambiguous.
    sin_azimuth = -np.cos(declination) * np.sin(hour_angle)
    cos_azimuth = np.sin(declination) * np.cos(latitude) - np.cos(
        declination
    ) * np.sin(latitude) * np.cos(hour_angle)
    azimuth = np.mod(np.degrees(np.arctan2(sin_azimuth, cos_azimuth)), 360.0)

    refraction = _refraction_deg(elevation, pressure_pa, temperature_c)
    apparent_elevation = elevation + refraction

    day_angle = 2.0 * np.pi * (np.mod(jd - 2451545.0, 365.25)) / 365.25

    return SolarPosition(
        zenith=90.0 - elevation,
        elevation=elevation,
        apparent_zenith=90.0 - apparent_elevation,
        apparent_elevation=apparent_elevation,
        azimuth=azimuth,
        declination=np.degrees(declination),
        hour_angle=np.degrees(hour_angle),
        equation_of_time_min=equation_of_time(day_angle),
    )

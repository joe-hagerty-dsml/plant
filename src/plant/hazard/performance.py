"""Hazard to *performance*: output falling while nothing breaks.

Soiling is conventionally an input — a monthly percentage someone types in.
This module is the other thing: a model in which soiling is the consequence
of the weather, where
a dry spring accumulates loss at a known rate and a 6 mm rain event clears it,
where a snowfall takes a string to zero until the module warms enough to shed
it, and where a gust above the stow threshold is a countable, attributable,
dated loss of generation rather than an availability factor.

That is what this module is: the translation from ``hzrd``'s daily met record
into per-interval derates the energy model can carry, with each one reported
as its own loss category rather than folded into a single number.

Four channels, in descending order of how much they are worth:

:func:`soiling` — the Kimber model. Loss accumulates linearly through dry
periods and a rain event above a threshold clears it. Worth 2-6% of annual
energy in a dry climate, which dwarfs every collection loss phase 2 measured.

:func:`snow_cover` — a Marion-style coverage model. Snowfall covers the
module; coverage releases in increments once the module is above freezing, at
a rate set by tilt. Worth little in the southwest and a great deal in the
mountain west.

:func:`stow_derate` — tracker stow above a wind threshold. Small in energy
terms and large in explanatory terms: it is the cleanest example in the whole
package of a hazard that costs generation without damaging anything.

:func:`inverter_ambient_derate` — a central inverter backing off above an
ambient knee, which happens at the hours of highest irradiance.

**Every model here is deliberately a *rate* times a *condition*, not a fitted
curve.** The rates are inputs with published ranges and the conditions come
from the weather. That split is what makes a result arguable: a reviewer can
reject a soiling rate of 0.2%/day without having to reject the model, and the
sensitivity to it is one argument away.

References
----------
Kimber, A., Mitchell, L., Nogradi, S., Wenger, H. (2006). "The effect of
soiling on large grid-connected photovoltaic systems in California and the
southwest region of the United States." *IEEE 4th World Conference on
Photovoltaic Energy Conversion*.

Marion, B., Schaefer, R., Caine, H., Sanchez, G. (2013). "Measured and
modeled photovoltaic system energy losses from snow for Colorado and
Wisconsin locations." *Solar Energy* 97, 112-121.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.hazard.forcing import HazardForcing

__all__ = [
    "Derates",
    "check_consistency",
    "soiling",
    "snow_cover",
    "stow_mask",
    "stow_derate",
    "inverter_ambient_derate",
    "conductor_temperature",
    "from_forcing",
]


@dataclass(frozen=True)
class Derates:
    """Per-interval multiplicative derates, each on [0, 1].

    One array per channel, all the same length, all meaning "the fraction of
    output that survives this effect". A value of 1.0 is the effect being
    absent, which is the default everywhere, so a run with no hazard forcing
    produces exactly the numbers phase 2 produced.

    Parameters
    ----------
    soiling, snow, stow:
        Applied to DC power, each reported as its own loss category by
        :func:`plant.electrical.simulate.simulate`.
    inverter_ac:
        Applied to the inverter's AC rating rather than to power, because
        that is what an ambient derate physically does — it lowers the
        ceiling, so it only costs energy in the hours that were clipping
        anyway.
    conductor_temp_c:
        Collection-conductor temperature per interval, replacing the
        constant the electrical model otherwise assumes.
    events:
        Counts worth reporting: stow intervals, snow-covered intervals, days
        since the last cleaning rain at the end of the series.
    assumed:
        Names of the channels whose magnitude came from a typed-in rate
        rather than from the weather. Carried so a report can say which part
        of a result is physics and which part is a parameter.
    """

    soiling: np.ndarray
    snow: np.ndarray
    stow: np.ndarray
    inverter_ac: np.ndarray
    conductor_temp_c: np.ndarray | None = None
    events: dict[str, float] | None = None
    assumed: tuple[str, ...] = ()

    @staticmethod
    def none(n: int) -> Derates:
        """No effect at all, which is what phase 2 ran with."""
        ones = np.ones(n)
        return Derates(
            soiling=ones.copy(),
            snow=ones.copy(),
            stow=ones.copy(),
            inverter_ac=ones.copy(),
            events={},
        )

    def __post_init__(self) -> None:
        shapes = {
            a.shape
            for a in (self.soiling, self.snow, self.stow, self.inverter_ac)
        }
        if len(shapes) != 1:
            raise ValueError(f"derate series have different shapes: {sorted(shapes)}")
        for name in ("soiling", "snow", "stow", "inverter_ac"):
            values = getattr(self, name)
            if np.any(values < 0.0) or np.any(values > 1.0):
                raise ValueError(
                    f"{name} derate leaves [0, 1]: "
                    f"{float(np.min(values)):.4f} to {float(np.max(values)):.4f}. "
                    "A derate above 1 is a gain, and none of these channels "
                    "can produce one."
                )

    def __len__(self) -> int:
        return int(self.soiling.size)

    def summary(self) -> str:
        lines = ["hazard performance derates"]
        for name in ("soiling", "snow", "stow", "inverter_ac"):
            values = getattr(self, name)
            lines.append(
                f"  {name:<12} mean {float(np.mean(values)):.4f}, "
                f"worst {float(np.min(values)):.4f}"
            )
        for key, value in sorted((self.events or {}).items()):
            # Some of these are counts and some are percentages; printing a
            # 1.4% loss as "1" is the kind of rounding that gets quoted.
            formatted = f"{value:,.2f}" if "%" in key else f"{value:,.0f}"
            lines.append(f"  {key}: {formatted}")
        if self.assumed:
            lines.append(f"  assumed rates: {', '.join(self.assumed)}")
        return "\n".join(lines)


def soiling(
    precipitation_mm: np.ndarray,
    *,
    rate_per_day: float = 0.0015,
    cleaning_threshold_mm: float = 6.0,
    grace_days: int = 0,
    max_loss: float = 0.12,
    initial_loss: float = 0.0,
) -> np.ndarray:
    """The Kimber soiling model: accumulate through dry spells, reset on rain.

    Returns the surviving fraction per interval, so 0.97 means 3% lost.

    Parameters
    ----------
    precipitation_mm:
        Per interval. Daily totals if the series is daily.
    rate_per_day:
        Fractional loss added per dry day. 0.0015 — 0.15% a day — is the
        middle of Kimber's California range; the Central Valley in summer
        runs nearer 0.003 and a wet temperate site nearer 0.0002. This is
        the parameter a reviewer should argue about, and the one the
        sensitivity sweep moves.
    cleaning_threshold_mm:
        Rain above this clears the array completely. Kimber's work used
        values in the 5-10 mm range; below about 5 mm a rain event is widely
        observed to make soiling *worse* by redistributing dust into a film,
        which this model does not represent and which is the reason the
        threshold is not simply "any rain".
    grace_days:
        Days after a cleaning event during which no soiling accumulates.
        Zero by default, which is the conservative choice.
    max_loss:
        Ceiling on accumulated loss. Soiling saturates — a surface can only
        hold so much dust before deposition and removal balance — and
        without a cap a long dry season produces a loss nobody has ever
        measured.
    initial_loss:
        Accumulated loss at the start of the series. Non-zero when
        continuing from a previous run.

    Notes
    -----
    The loop is sequential because the state is: today's soiling depends on
    yesterday's and on whether it rained. That is not vectorizable without
    changing the model, and at 8,760 intervals it does not need to be.
    """
    if not 0.0 <= initial_loss <= 1.0:
        raise ValueError("initial_loss must be in [0, 1]")
    if rate_per_day < 0.0:
        raise ValueError("rate_per_day cannot be negative")

    rain = np.asarray(precipitation_mm, dtype=float)
    loss = np.empty(rain.shape, dtype=float)
    current = float(initial_loss)
    grace_left = 0

    for i, millimetres in enumerate(rain):
        if np.isfinite(millimetres) and millimetres >= cleaning_threshold_mm:
            current = 0.0
            grace_left = grace_days
        elif grace_left > 0:
            grace_left -= 1
        else:
            current = min(current + rate_per_day, max_loss)
        loss[i] = current

    return 1.0 - loss


def snow_cover(
    snowfall_mm: np.ndarray,
    temp_module_c: np.ndarray,
    *,
    tilt_deg: float = 25.0,
    coverage_threshold_mm: float = 1.0,
    slide_coefficient: float = 0.197,
    substring_penalty: float = 1.0,
    initial_coverage: float = 0.0,
) -> np.ndarray:
    """Marion-style snow coverage, returning the surviving fraction.

    Snowfall above a threshold covers the module; coverage releases in
    increments of ``slide_coefficient * sin(tilt)`` per interval once the
    module is above freezing.

    Parameters
    ----------
    snowfall_mm:
        Liquid-equivalent snowfall per interval. ``hzrd`` publishes
        ``snow_fraction`` alongside ``precipitation``; their product is this.
    temp_module_c:
        Module temperature, not ambient. Snow slides when the glass warms,
        which it does under irradiance well before the air reaches freezing —
        the single most important detail in the model, and the reason it
        takes module temperature rather than the daily mean the forcing
        carries.
    tilt_deg:
        Surface tilt. The sine sets how fast snow releases, which is why a
        5-degree tracker in stow holds snow for days and a 35-degree fixed
        array sheds it in an afternoon.
    substring_penalty:
        How much worse partial coverage is than its area fraction. A module's
        cells are wired in substrings behind bypass diodes, so snow across
        the bottom row of cells takes out a whole substring rather than its
        own area: the real relation is closer to a step than to a line.
        1.0 is the linear assumption and is optimistic; 2.0 to 3.0 is closer
        to measurements on a landscape-mounted module. Left at 1.0 by default
        and named in :attr:`Derates.assumed` when it is not.

    Notes
    -----
    What this does not model: snow blowing off without melting, drifting
    between rows, the ground-reflected gain a snow-covered field gives a
    bifacial module, or the fact that a cleared module in a snowy field runs
    cooler and therefore better. The first two cost energy and the last two
    earn it, so the sign of the net omission is genuinely unclear, which is
    worth more to know than a confident number.
    """
    snow = np.asarray(snowfall_mm, dtype=float)
    temp = np.asarray(temp_module_c, dtype=float)
    if snow.shape != temp.shape:
        raise ValueError("snowfall and module temperature must be the same length")

    release = slide_coefficient * np.sin(np.radians(tilt_deg))
    coverage = np.empty(snow.shape, dtype=float)
    current = float(initial_coverage)

    for i in range(snow.size):
        falling = np.isfinite(snow[i]) and snow[i] >= coverage_threshold_mm
        if falling:
            current = 1.0
        elif np.isfinite(temp[i]) and temp[i] > 0.0:
            current = max(current - release, 0.0)
        coverage[i] = current

    effective = np.clip(coverage * substring_penalty, 0.0, 1.0)
    return 1.0 - effective


def stow_mask(
    wind_speed_ms: np.ndarray, *, stow_threshold_ms: float = 20.0
) -> np.ndarray:
    """Intervals in which a tracker would be commanded to stow.

    20 m/s is a common threshold for a single-axis tracker; manufacturers
    publish values from 16 to 25 and some stow on gust rather than on
    sustained wind, which is why the threshold is an argument. Pass the gust
    series rather than the mean if that is what the tracker's controller
    watches — ``hzrd`` publishes both.
    """
    return np.asarray(wind_speed_ms, dtype=float) >= stow_threshold_ms


def stow_derate(
    wind_speed_ms: np.ndarray,
    *,
    stow_threshold_ms: float = 20.0,
    poa_tracked: np.ndarray | None = None,
    poa_stowed: np.ndarray | None = None,
    assumed_retention: float | None = None,
) -> tuple[np.ndarray, int]:
    """What a stow costs, as a surviving fraction, plus the interval count.

    A stowed tracker is a flat panel. How much irradiance a flat panel
    receives relative to a tracking one is a transposition question, and this
    package does not have a transposition model yet — phase 3's resource
    layer is where that arrives. So the caller supplies the answer one of two
    ways, and has to pick:

    - ``poa_tracked`` and ``poa_stowed``: the ratio is computed per interval
      and is **exact given the inputs**. Use this when a resource model has
      produced both.
    - ``assumed_retention``: a single fraction, typically 0.3 to 0.5 for a
      windy daylight hour, applied during stow intervals. It is an assumption
      and the returned derate is flagged as one by :func:`from_forcing`.

    Passing neither raises, rather than defaulting to something plausible.
    A stow loss is a number somebody will quote, and it should not come from
    a default nobody chose.
    """
    stowed = stow_mask(wind_speed_ms, stow_threshold_ms=stow_threshold_ms)
    count = int(np.sum(stowed))

    if poa_tracked is not None and poa_stowed is not None:
        tracked = np.asarray(poa_tracked, dtype=float)
        flat = np.asarray(poa_stowed, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(tracked > 0.0, flat / np.where(tracked > 0, tracked, 1.0), 1.0)
        return np.where(stowed, np.clip(ratio, 0.0, 1.0), 1.0), count

    if assumed_retention is not None:
        if not 0.0 <= assumed_retention <= 1.0:
            raise ValueError("assumed_retention must be in [0, 1]")
        return np.where(stowed, assumed_retention, 1.0), count

    raise ValueError(
        "stow_derate needs either (poa_tracked, poa_stowed) or "
        "assumed_retention. There is no defensible default: how much a flat "
        "panel receives relative to a tracking one depends on the sun "
        "position in the hours the wind happened to blow."
    )


def inverter_ambient_derate(
    temp_air_c: np.ndarray,
    *,
    knee_c: float = 45.0,
    slope_per_k: float = 0.02,
    floor: float = 0.7,
) -> np.ndarray:
    """A central inverter's AC rating, as a fraction, against ambient.

    Returns 1.0 up to ``knee_c`` and falls linearly above it. 2%/K above
    45 °C is a representative published characteristic for an outdoor-rated
    central inverter; the knee and slope vary by model and enclosure and
    neither is in the CEC list, which is why both are arguments.

    This multiplies the **rating**, not the power, so it costs energy only in
    the intervals that were clipping anyway — which is the correct and
    slightly counterintuitive behaviour: a hot afternoon on an
    under-irradiated day costs nothing at all.
    """
    temp = np.asarray(temp_air_c, dtype=float)
    reduction = slope_per_k * np.maximum(temp - knee_c, 0.0)
    return np.clip(1.0 - reduction, floor, 1.0)


def conductor_temperature(
    temp_air_c: np.ndarray,
    *,
    buried: bool = True,
    soil_offset_c: float = 4.0,
    damping: float = 0.35,
    annual_mean_c: float | None = None,
) -> np.ndarray:
    """Collection-conductor temperature from air temperature.

    A buried MV circuit does not track the air: soil at burial depth lags and
    damps the surface swing, which is why the electrical model's default is a
    single 50 °C rather than an hourly series. Given a real temperature
    record this does better — damping the swing about the annual mean and
    adding the offset a buried cable's own losses contribute.

    Parameters
    ----------
    buried:
        ``False`` returns the air temperature unchanged, for an overhead or
        in-air run.
    damping:
        How much of the air temperature's excursion from the annual mean
        reaches burial depth. 0.35 is representative for a metre of cover;
        the real figure depends on soil thermal diffusivity and on the depth.
    soil_offset_c:
        Added after damping, for the heat the circuit's own losses put into
        the backfill.
    """
    temp = np.asarray(temp_air_c, dtype=float)
    if not buried:
        return temp
    mean = float(np.nanmean(temp)) if annual_mean_c is None else annual_mean_c
    return mean + damping * (temp - mean) + soil_offset_c


def from_forcing(
    forcing: HazardForcing,
    *,
    per_day: int = 24,
    temp_module_c: np.ndarray | None = None,
    temp_air_hourly_c: np.ndarray | None = None,
    tilt_deg: float = 25.0,
    soiling_rate_per_day: float = 0.0015,
    cleaning_threshold_mm: float = 6.0,
    max_soiling_loss: float = 0.12,
    stow_threshold_ms: float | None = None,
    assumed_stow_retention: float | None = None,
    substring_penalty: float = 1.0,
    inverter_knee_c: float | None = 45.0,
    buried_collection: bool = True,
) -> Derates:
    """Build every derate from one daily forcing series.

    Parameters
    ----------
    per_day:
        Sub-intervals per day in the energy model. The daily forcing is
        broadcast across them, with the caveats on
        :meth:`~plant.hazard.forcing.HazardForcing.broadcast`.
    temp_module_c, temp_air_hourly_c:
        The hourly series the energy model already has. Passing them is
        strongly preferred to letting the daily mean be broadcast: snow
        sheds on module temperature, and a daily mean cannot see the
        afternoon the glass went above freezing. When ``temp_module_c`` is
        omitted the broadcast daily mean is used and the snow result is
        pessimistic — it will hold snow through days that actually cleared.
    stow_threshold_ms:
        ``None`` disables the stow channel, which is correct for a
        fixed-tilt array: there is nothing to stow.

    Notes
    -----
    Soiling and snow are computed on the **daily** series and then broadcast,
    not computed on the broadcast series. That matters: both models
    accumulate per interval, so running them on 8,760 hourly rows with a
    daily rate would multiply the accumulation by 24.
    """
    (precip,) = forcing.require("precipitation")
    assumed: list[str] = ["soiling rate", "soiling cleaning threshold"]

    daily_soiling = soiling(
        precip,
        rate_per_day=soiling_rate_per_day,
        cleaning_threshold_mm=cleaning_threshold_mm,
        max_loss=max_soiling_loss,
    )

    if "snow_fraction" in forcing.met:
        snowfall = precip * forcing.met["snow_fraction"]
    else:
        # No phase split in the table: fall back on the daily mean
        # temperature, which is the crudest possible split and is named as
        # an assumption for exactly that reason.
        (mean_temp,) = forcing.require("mean_temperature")
        snowfall = np.where(mean_temp <= 1.0, precip, 0.0)
        assumed.append("snow phase split from daily mean temperature")

    module_daily = (
        forcing.met["mean_temperature"]
        if "mean_temperature" in forcing.met
        else np.zeros_like(precip)
    )
    daily_snow_temp = module_daily

    wide = forcing.broadcast(per_day)
    soiling_series = np.repeat(daily_soiling, per_day)

    if temp_module_c is not None:
        module_series = np.asarray(temp_module_c, dtype=float)
        if module_series.size != soiling_series.size:
            raise ValueError(
                f"temp_module_c has {module_series.size} values for "
                f"{soiling_series.size} intervals"
            )
        snow_series = snow_cover(
            np.repeat(snowfall, per_day) / per_day,
            module_series,
            tilt_deg=tilt_deg,
            slide_coefficient=0.197 / per_day * 24.0,
            substring_penalty=substring_penalty,
        )
    else:
        snow_series = np.repeat(
            snow_cover(
                snowfall,
                daily_snow_temp,
                tilt_deg=tilt_deg,
                substring_penalty=substring_penalty,
            ),
            per_day,
        )
        assumed.append("snow shedding on daily mean temperature")

    if substring_penalty != 1.0:
        assumed.append("snow substring penalty")

    events: dict[str, float] = {
        "intervals with snow on the modules": float(np.sum(snow_series < 1.0)),
        "soiling loss at end of series, %": float(100.0 * (1.0 - daily_soiling[-1])),
    }

    if stow_threshold_ms is None:
        stow_series = np.ones_like(soiling_series)
    else:
        stow_series, count = stow_derate(
            wide["wind_speed"],
            stow_threshold_ms=stow_threshold_ms,
            assumed_retention=assumed_stow_retention,
        )
        events["tracker stow intervals"] = float(count)
        if assumed_stow_retention is not None:
            assumed.append("stow irradiance retention")

    air = (
        np.asarray(temp_air_hourly_c, dtype=float)
        if temp_air_hourly_c is not None
        else wide["max_temperature"]
    )
    if inverter_knee_c is None:
        inverter_series = np.ones_like(soiling_series)
    else:
        inverter_series = inverter_ambient_derate(air, knee_c=inverter_knee_c)
        assumed.append("inverter ambient knee and slope")

    return Derates(
        soiling=soiling_series,
        snow=snow_series,
        stow=stow_series,
        inverter_ac=inverter_series,
        conductor_temp_c=conductor_temperature(air, buried=buried_collection),
        events=events,
        assumed=tuple(assumed),
    )


def check_consistency(
    forcing: HazardForcing,
    temp_air_hourly_c: np.ndarray,
    *,
    per_day: int = 24,
    tolerance_k: float = 3.0,
) -> dict[str, float]:
    """Compare the daily forcing against the hourly weather it will run with.

    Two sources describe the same days: ``hzrd``'s gold rows and whatever
    produced the energy model's hourly temperature. If they disagree, every
    result is a blend of two different years and no amount of internal
    consistency will show it. This aggregates the hourly series to daily and
    reports the worst disagreement in the mean and the maximum.

    Returns a dictionary rather than raising, because a disagreement is
    sometimes legitimate — a reanalysis cell and a site met station are not
    the same thermometer — and the caller is the one who knows whether 4 K
    is a bug or a bias worth stating.
    """
    hourly = np.asarray(temp_air_hourly_c, dtype=float)
    expected = len(forcing) * per_day
    if hourly.size != expected:
        raise ValueError(
            f"hourly series has {hourly.size} values; {len(forcing)} days at "
            f"{per_day} per day needs {expected}"
        )
    by_day = hourly.reshape(len(forcing), per_day)
    out: dict[str, float] = {}

    if "mean_temperature" in forcing.met:
        difference = by_day.mean(axis=1) - forcing.met["mean_temperature"]
        out["worst daily mean difference, K"] = float(
            difference[int(np.nanargmax(np.abs(difference)))]
        )
    if "max_temperature" in forcing.met:
        difference = by_day.max(axis=1) - forcing.met["max_temperature"]
        out["worst daily maximum difference, K"] = float(
            difference[int(np.nanargmax(np.abs(difference)))]
        )
    out["beyond tolerance, days"] = float(
        np.sum(
            np.abs(by_day.mean(axis=1) - forcing.met.get("mean_temperature", by_day.mean(axis=1)))
            > tolerance_k
        )
    )
    return out

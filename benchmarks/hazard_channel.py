"""What the hazard channel is worth, against the collection system it dwarfs.

Phase 2 measured the collection system at 1.21% of ideal DC energy and spent a
document explaining why that is lower than the published rule of thumb. This
script runs the same plant with the hazard channel switched on and asks the
obvious follow-up: how does that compare with the losses the weather causes?

The answer reorders the loss stack, and it is the argument for phase 3
existing. A derate you type in and a derate the weather produces are not the
same object, and the difference between them is larger than everything the
electrical model resolves.

Usage
-----
    python benchmarks/hazard_channel.py [--offline] [--out PATH]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collection_loss import build_catalog, choose_parts  # noqa: E402
from synthetic_year import Site, clear_sky_year, dry_climate_precipitation  # noqa: E402

from plant.electrical import Weather, reference_plant, simulate  # noqa: E402
from plant.hazard import HazardForcing, from_forcing  # noqa: E402

#: Kimber's range, as the soiling docstring states it: a wet temperate site at
#: the bottom, the Central Valley in summer at the top.
SOILING_RATES = (0.0002, 0.0015, 0.0030)


def build_forcing(site: Site, temp_air: np.ndarray) -> HazardForcing:
    """A daily forcing series standing in for an ``hzrd`` gold export.

    The met columns are aggregated from the same hourly series the energy
    model runs on, which guarantees the two agree — a luxury a real run does
    not have, and the reason
    :func:`plant.hazard.performance.check_consistency` exists.
    """
    daily = temp_air.reshape(365, 24)
    start = np.datetime64("2026-01-01", "D")
    return HazardForcing(
        dates=start + np.arange(365).astype("timedelta64[D]"),
        met={
            "precipitation": dry_climate_precipitation(),
            "mean_temperature": daily.mean(axis=1),
            "max_temperature": daily.max(axis=1),
            "min_temperature": daily.min(axis=1),
            "wind_speed": np.full(365, site.wind_speed_ms),
            "humidity": np.full(365, 35.0),
        },
        cell="synthetic",
        source="benchmarks/synthetic_year.py",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--on", type=date.fromisoformat, default=date.today())
    parser.add_argument("--out", type=Path, default=Path("docs/hazard-channel.md"))
    args = parser.parse_args()

    parts = choose_parts(build_catalog(args.on, args.offline))
    site = Site()
    poa, aoi, temp_air, wind = clear_sky_year(site)
    weather = Weather(poa_global=poa, temp_air=temp_air, wind_speed=wind, aoi_deg=aoi)
    design = reference_plant(**parts, poi_limit_mw=100.0, auxiliary_kw=250.0)
    forcing = build_forcing(site, temp_air)

    clean = simulate(design, weather).waterfall

    rows = [
        "| soiling rate | soiling | snow | clipping | collection | net PR | net MWh |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| none (phase 2) | — | — | {100 * clean.share('inverter_clipping_w'):.2f}% | "
        f"{100 * clean.collection_share:.2f}% | "
        f"{100 * clean.performance_ratio:.2f}% | {clean.net_mwh:,.0f} |",
    ]
    runs = {}
    for rate in SOILING_RATES:
        derates = from_forcing(
            forcing,
            per_day=24,
            temp_air_hourly_c=temp_air,
            temp_module_c=weather.temp_cell,
            tilt_deg=site.tilt_deg,
            soiling_rate_per_day=rate,
            stow_threshold_ms=None,  # fixed tilt: nothing to stow
        )
        waterfall = simulate(design, weather, derates=derates).waterfall
        runs[rate] = (waterfall, derates)
        rows.append(
            f"| {100 * rate:.2f}%/day | {100 * waterfall.share('soiling_w'):.2f}% | "
            f"{100 * waterfall.share('snow_w'):.2f}% | "
            f"{100 * waterfall.share('inverter_clipping_w'):.2f}% | "
            f"{100 * waterfall.collection_share:.2f}% | "
            f"{100 * waterfall.performance_ratio:.2f}% | {waterfall.net_mwh:,.0f} |"
        )

    # The ambient channel separately, because at this site it does nothing:
    # the hottest day reaches 44.9 C against a 45 C knee. A knee one degree
    # lower is the demonstration that the channel is wired up at all, and the
    # contrast is the point - an inverter derate is a cliff, not a slope.
    hot_knee = from_forcing(
        forcing,
        per_day=24,
        temp_air_hourly_c=temp_air,
        temp_module_c=weather.temp_cell,
        tilt_deg=site.tilt_deg,
        soiling_rate_per_day=0.0015,
        stow_threshold_ms=None,
        inverter_knee_c=40.0,
    )
    hot_run = simulate(design, weather, derates=hot_knee).waterfall

    mid, mid_derates = runs[0.0015]
    # How many hot hours were also clipping hours: the only hours an ambient
    # derate can cost anything in.
    overlap = int(np.sum((temp_air > 40.0) & (mid.inverter_clipping_w > 0.0)))
    lines = [
        "# The hazard channel, against the collection system",
        "",
        "Regenerated by `benchmarks/hazard_channel.py`. Every number is produced",
        "by that script and none is transcribed.",
        "",
        "## The run",
        "",
        "```",
        design.describe(),
        "```",
        "",
        f"A clear-sky year at {site.latitude_deg:g}°N with a deterministic desert",
        f"rainfall record: {dry_climate_precipitation().sum():.0f} mm over "
        f"{int((dry_climate_precipitation() > 0).sum())} wet days, of which "
        f"{int((dry_climate_precipitation() >= 6).sum())} clear the array and the",
        "rest do not. See `benchmarks/synthetic_year.py` for why the series is",
        "written down rather than drawn.",
        "",
        "## Soiling rate against everything else",
        "",
        *rows,
        "",
        "## The inverter ambient derate, and why it costs nothing here",
        "",
        f"At the default 45 °C knee the channel never engages: the hottest hour "
        f"of this year reaches {temp_air.max():.1f} °C, so the derate is "
        f"{float(np.min(mid_derates.inverter_ac)):.4f} at its worst.",
        "",
        "Moving the knee to 40 °C engages it — the derate falls to "
        f"{float(np.min(hot_knee.inverter_ac)):.4f} at the worst hour — and it still "
        f"costs {hot_run.net_mwh - mid.net_mwh:+,.0f} MWh.",
        f"Of the {int(np.sum(temp_air > 40.0)):,} hours above 40 °C, "
        f"{overlap:,} are hours the plant was clipping, which is the only kind of "
        "hour an ambient derate can cost anything in.",
        "",
        "That near-zero overlap is a real result rather than a null one. The",
        "diurnal temperature peak lags solar noon by about three hours, so the",
        "hottest hours of a clear day are hours when the array has already come off",
        "its peak and is no longer pinned against the inverter's rating. An ambient",
        "derate lowers the *ceiling*; by the time the ceiling comes down, output has",
        "already left it.",
        "",
        "Which means the published generalisation — that inverter ambient derating",
        "costs utility-scale PV a fraction of a per cent a year — is right here for",
        "a reason that has nothing to do with the derate's magnitude, and would stop",
        "being right at a site whose temperature peak coincided with its irradiance",
        "peak, or on a plant with a high enough DC/AC ratio to clip into the",
        "afternoon. Both are testable with this model and neither is a derate.",
        "",
        "## What this says",
        "",
        f"At Kimber's mid-range rate of 0.15%/day, soiling costs "
        f"**{100 * mid.share('soiling_w'):.2f}%** of ideal DC energy — against the "
        f"**{100 * clean.collection_share:.2f}%** the entire collection system",
        "loses. The hazard channel is larger than everything phase 2 resolved, by",
        f"a factor of {mid.share('soiling_w') / clean.collection_share:.1f}, and it",
        "is the channel usually represented as a monthly number someone types in.",
        "",
        "Three things follow, and the third is the uncomfortable one.",
        "",
        "**The rate is the whole answer.** Across Kimber's published range the",
        f"soiling loss moves from {100 * runs[0.0002][0].share('soiling_w'):.2f}% to "
        f"{100 * runs[0.0030][0].share('soiling_w'):.2f}% — a factor of "
        f"{runs[0.0030][0].share('soiling_w') / runs[0.0002][0].share('soiling_w'):.0f}. "
        "No amount of",
        "careful electrical modelling closes a gap that size, which is why the rate",
        "is an argument with a published range rather than a constant.",
        "",
        "**What the model adds over a typed-in number is the *timing*.** A monthly",
        "percentage cannot say that the loss peaks just before the monsoon breaks",
        "and resets in an afternoon, and it cannot interact with a price series —",
        "which is where this couples to `mkt` and `arb` and where a merchant plant's",
        "capture rate is decided.",
        "",
        "**And the honest caution:** this run's rainfall is a written-down pattern,",
        "not a weather record. The mechanism is real and the magnitude is Kimber's;",
        "the dates are invented. Replacing them with an `hzrd` gold export is a",
        "one-line change to `build_forcing` and is what phase 3 is for.",
        "",
        "## Derate summary at the mid-range rate",
        "",
        "```",
        mid_derates.summary(),
        "```",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

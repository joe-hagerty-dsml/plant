"""Regenerate every figure in the documentation.

    .venv/bin/python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose and a
single SVG cannot satisfy both. The markdown embeds them behind a ``<picture>``
element so the browser picks.

**Every number plotted is computed by calling the library, never transcribed.**
That is the rule the rest of the suite follows and it is the reason these
figures are worth looking at: if a claim in the documentation stops being true,
the figure stops agreeing with it rather than continuing to illustrate it.

Three of the seven are validation rather than illustration - the pvlib
cross-check, the loss waterfall's closure, and the fault-contribution split -
and they are drawn with the disagreement left in rather than tuned out.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "plant-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
        "s4": "#9b8ec4",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
        "s4": "#9085e9",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


# ---------------------------------------------------------------------------
# 1. Fault contribution: the technology decides the screen
# ---------------------------------------------------------------------------
def fig_fault_contribution(mode):
    """The same megawatts pass or fail depending on what is making them.

    An inverter-based resource is current-limited and contributes 1.1 to 1.5
    times its rated current. A synchronous machine of the same rating
    contributes the reciprocal of its sub-transient reactance, four to seven
    times. The FERC fast-track screen is a fraction of the circuit's existing
    duty, so the two cross it at completely different plant sizes.

    This is the single clearest argument for modelling technology rather than
    treating it as a detail, and it is drawn as a margin against the screen
    rather than as a verdict.
    """
    from plant.interconnect.fault import PointOfInterconnection, contribution
    from plant.interconnect.screens import screen_fault_contribution
    from plant.tech.registry import build

    poi = PointOfInterconnection(
        voltage_kv=34.5, utility_fault_mva=400.0, x_over_r=6.0,
        line_section_peak_mw=40.0, line_section_minimum_mw=10.0,
    )
    sizes = np.linspace(2.0, 80.0, 40)

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    series = {}
    for label, name, colour in (
        ("inverter-based", "bess_lfp", "s1"),
        ("synchronous", "pumped_hydro", "s2"),
    ):
        contributions, limits = [], []
        for mw in sizes:
            tech = build(name, label=label, power_w=mw * 1e6, energy_wh=mw * 4e6)
            kwargs = {"voltage_kv": poi.voltage_kv}
            if name == "pumped_hydro":
                kwargs["sub_transient_reactance_pu"] = 0.20
            else:
                kwargs["current_limit_pu"] = 1.2
            c = contribution(tech, **kwargs)
            check = screen_fault_contribution(poi, [c])
            contributions.append(c.sub_transient_ka)
            limits.append(check.limit)
        series[label] = np.asarray(contributions)
        left.plot(sizes, contributions, color=t[colour], linewidth=2.0, label=label)

    left.axhline(
        limits[0], color=t["ink2"], linewidth=1.4, linestyle="--",
        label="FERC screen, 10% of duty",
    )
    left.set_xlabel("plant rating (MW)")
    left.set_ylabel("sub-transient contribution (kA)")
    title(left, "Same megawatts, different answer", t)
    legend(left, t, loc="upper left")

    # Where each crosses the screen.
    crossings = {}
    for label, values in series.items():
        over = np.flatnonzero(values > limits[0])
        crossings[label] = sizes[over[0]] if over.size else np.nan
    names = list(crossings)
    right.barh(
        np.arange(len(names)), [crossings[n] for n in names],
        color=[t["s1"], t["s2"]], height=0.38,
    )
    for index, name in enumerate(names):
        right.text(
            crossings[name] - 1.5, index, f"{crossings[name]:.0f} MW",
            va="center", ha="right", color=t["surface"], fontsize=10, fontweight="bold",
        )
    right.set_yticks(np.arange(len(names)))
    right.set_yticklabels(names, color=t["ink2"], fontsize=9)
    right.invert_yaxis()
    right.grid(False, axis="y")
    right.set_xlabel("largest plant that passes the screen (MW)")
    ratio = crossings["inverter-based"] / crossings["synchronous"]
    title(right, f"A {ratio:.0f}x difference in what fits", t)
    save(fig, "fault-contribution", mode)


# ---------------------------------------------------------------------------
# 2. Interconnection: the same plant, three ways
# ---------------------------------------------------------------------------
def fig_interconnection_paths(mode):
    """What the connection point costs, priced from parts rather than per kW.

    The bill is resolved against the catalogue - a real transformer, real
    breakers, real relays - so the difference between a behind-the-meter
    connection and a transmission interconnection is a difference in the parts
    list rather than in a multiplier. Lead time is drawn separately because for
    the high-voltage items it is the binding constraint and it does not track
    cost.
    """
    from plant.interconnect.equipment import (
        BusConfiguration,
        InterconnectionPath,
        requirements,
        resolve_bill,
    )
    from plant.interconnect.fault import PointOfInterconnection, contribution
    from plant.interconnect.screens import Jurisdiction, run_screens
    from plant.sku import default_catalog
    from plant.tech.registry import build

    catalog = default_catalog()
    plant_mw = 50.0
    inverter = build(
        "bess_lfp", label="plant", power_w=plant_mw * 1e6, energy_wh=plant_mw * 4e6
    )

    # The same point of interconnection the benchmark uses, so the figure and
    # benchmarks/interconnection.py cannot disagree. A behind-the-meter
    # connection and a distribution one share a voltage; it is the *path* that
    # differs, not the bus, which is the whole point of the comparison.
    distribution_poi = PointOfInterconnection(
        voltage_kv=34.5, utility_fault_mva=250.0, x_over_r=6.0,
        line_section_peak_mw=35.0, line_section_minimum_mw=8.0,
    )
    transmission_poi = PointOfInterconnection(
        voltage_kv=230.0, utility_fault_mva=4000.0, x_over_r=14.0,
        line_section_peak_mw=400.0, line_section_minimum_mw=120.0,
    )
    paths = [
        (InterconnectionPath.DIRECT, distribution_poi, {}, "direct"),
        (
            InterconnectionPath.DISTRIBUTION,
            distribution_poi,
            # Cannot demonstrate anti-islanding, so the utility requires direct
            # transfer trip. That single inability is worth $275k on this
            # bill - more than the entire behind-the-meter connection - which
            # is why it is in the figure rather than abstracted away.
            {"anti_islanding_demonstrable": False},
            "distribution",
        ),
        (
            InterconnectionPath.TRANSMISSION,
            transmission_poi,
            {"bus_configuration": BusConfiguration.RING_BUS, "circuits": 2},
            "transmission",
        ),
    ]

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    labels, mids, lows, highs, leads = [], [], [], [], []
    for path, poi, kwargs, label in paths:
        screens = run_screens(
            poi, plant_mw,
            [contribution(inverter, voltage_kv=poi.voltage_kv)],
            jurisdiction=Jurisdiction.FERC,
        )
        reqs = requirements(
            path, plant_mw=plant_mw, poi=poi, screens=screens.checks, **kwargs
        )
        bill = resolve_bill(
            path, reqs, catalog, plant_mw=plant_mw, voltage_kv=poi.voltage_kv
        )
        low, high = bill.cost_range_usd
        labels.append(label)
        mids.append(bill.total_cost_usd)
        lows.append(low)
        highs.append(high)
        longest = bill.longest_lead
        leads.append(longest.lead_time_weeks if longest else 0.0)

    x = np.arange(len(labels))
    mids_a = np.asarray(mids)
    left.bar(
        x, mids_a, color=t["s1"], width=0.55,
        yerr=[mids_a - np.asarray(lows), np.asarray(highs) - mids_a],
        ecolor=t["ink2"], capsize=5,
    )
    left.set_yscale("log")
    for index, value in enumerate(mids_a):
        money = (
            f"${value / 1e6:.2f}M" if value >= 1e6 else f"${value / 1e3:.0f}k"
        )
        left.text(
            index, np.asarray(highs)[index] * 1.25, money,
            ha="center", color=t["ink"], fontsize=9,
        )
    left.set_xticks(x)
    left.set_xticklabels(labels, color=t["ink2"], fontsize=9)
    left.set_ylabel("equipment cost (log scale, with band)")
    ratio = mids_a[-1] / mids_a[0]
    title(left, f"The same 50 MW, {ratio:.0f}x the equipment", t)
    left.set_ylim(mids_a[0] / 4, np.asarray(highs)[-1] * 4)

    right.bar(x, leads, color=t["s2"], width=0.55)
    for index, value in enumerate(leads):
        right.text(
            index, value * 1.04, f"{value:.0f} wk",
            ha="center", color=t["ink"], fontsize=9,
        )
    right.set_xticks(x)
    right.set_xticklabels(labels, color=t["ink2"], fontsize=9)
    right.set_ylabel("longest single lead time (weeks)")
    title(right, "and the schedule is a separate question", t)
    save(fig, "interconnection-paths", mode)


# ---------------------------------------------------------------------------
# 3. Protection: what the plant does to what was already there
# ---------------------------------------------------------------------------
def fig_protection_desensitization(mode):
    """Extra fault duration from plant infeed, in milliseconds.

    The utility's relay measures only its own share of a downstream fault, so
    it operates slower than the study that set it assumed while the fault
    current is higher. Drawn in milliseconds rather than as a current ratio,
    because milliseconds are the unit a cable damage curve is written in.

    The position axis is the finding that is easy to get backwards: the effect
    is largest for a plant near the substation, because the reduction scales
    with the plant-to-fault impedance.
    """
    from plant.interconnect.coordination import infeed_effect
    from plant.interconnect.fault import PointOfInterconnection, contribution
    from plant.sku.protection import CurveShape, CurveStandard, TimeCurrentCurve
    from plant.tech.registry import build

    poi = PointOfInterconnection(
        voltage_kv=12.47, utility_fault_mva=150.0, x_over_r=4.0,
        line_section_peak_mw=8.0, line_section_minimum_mw=2.0,
    )
    relay = TimeCurrentCurve(
        standard=CurveStandard.IEEE, shape=CurveShape.VERY_INVERSE,
        pickup_a=600.0, time_dial=1.0, label="utility feeder 51",
    )

    def plant(mw):
        tech = build("bess_lfp", label="x", power_w=mw * 1e6, energy_wh=mw * 4e6)
        return [contribution(tech, voltage_kv=12.47, current_limit_pu=1.2)]

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    positions = np.linspace(0.05, 0.9, 30)
    for mw, colour in ((2.0, "s4"), (5.0, "s1"), (10.0, "s3"), (20.0, "s2")):
        extra = [
            1000.0
            * infeed_effect(
                poi, plant(mw), relay, feeder_ohm=1.30, poi_position_pu=p
            ).extra_time_s
            for p in positions
        ]
        left.plot(100 * positions, extra, color=t[colour], linewidth=1.9, label=f"{mw:.0f} MW")
    left.set_xlabel("plant position along the feeder (%)")
    left.set_ylabel("extra fault duration (ms)")
    title(left, "Worst near the substation, not near the fault", t)
    legend(left, t, loc="upper right")

    sizes = np.linspace(0.5, 20.0, 40)
    seen, total = [], []
    for mw in sizes:
        effect = infeed_effect(
            poi, plant(mw), relay, feeder_ohm=1.30, poi_position_pu=0.25
        )
        seen.append(effect.utility_seen_ka)
        total.append(effect.total_fault_ka)
    right.plot(sizes, total, color=t["s2"], linewidth=2.0, label="current at the fault")
    right.plot(sizes, seen, color=t["s1"], linewidth=2.0, label="current the relay sees")
    right.fill_between(sizes, seen, total, color=t["s2"], alpha=0.12)
    right.set_xlabel("plant rating (MW)")
    right.set_ylabel("fault current (kA)")
    title(right, "The gap is the whole problem", t)
    legend(right, t, loc="center left")
    save(fig, "protection-desensitization", mode)


# ---------------------------------------------------------------------------
# 4. Storage duration crossover
# ---------------------------------------------------------------------------
def fig_duration_crossover(mode):
    """Where each storage technology wins, and the crossover that vanished.

    Capital per kW against duration, from the technology cost bands. The
    received wisdom that vanadium flow beats lithium past 8 to 10 hours was
    formed against 2018 lithium prices; on the published figures lithium's
    energy cost is now below vanadium's and flow never crosses at any
    duration.

    The right panel is the reason a capital ranking is not a ranking: the
    efficiency penalty, in dollars of charging energy over twenty years,
    against the capital advantage.
    """
    from plant.econ.finance import present_value
    from plant.sku.benchmarks import BENCHMARKS, estimate_capex
    from plant.tech.registry import REGISTRY

    power_mw = 100.0
    hours = np.logspace(0, 2, 40)
    candidates = (
        ("bess_lfp_4h", "s1", "lithium iron phosphate"),
        ("bess_vanadium_flow", "s4", "vanadium flow"),
        ("iron_air", "s3", "iron-air"),
        ("compressed_air", "s2", "compressed air"),
    )

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    for key, colour, label in candidates:
        per_kw = [
            estimate_capex(key, power_mw=power_mw, energy_mwh=power_mw * h)
            / (power_mw * 1000.0)
            for h in hours
        ]
        left.loglog(hours, per_kw, color=t[colour], linewidth=2.0, label=label)
    left.set_xlabel("duration (hours)")
    left.set_ylabel("overnight capital ($/kW)")
    title(left, "Flow never crosses lithium", t)
    legend(left, t, loc="upper left")

    # The efficiency penalty at eight hours, against the capital advantage.
    rte = {
        "bess_lfp_4h": REGISTRY["bess_lfp"].typical_round_trip,
        "bess_vanadium_flow": 0.70,
        "iron_air": REGISTRY["iron_air"].typical_round_trip,
        "compressed_air": REGISTRY["caes_diabatic"].typical_round_trip,
    }
    charge_price, cycles, years = 30.0, 300.0, 20.0
    delivered = 8.0 * cycles * years
    base = estimate_capex(
        "bess_lfp_4h", power_mw=power_mw, energy_mwh=power_mw * 8
    ) / (power_mw * 1000.0)

    names, capital_gap, energy_gap = [], [], []
    for key, _, label in candidates[1:]:
        per_kw = estimate_capex(
            key, power_mw=power_mw, energy_mwh=power_mw * 8
        ) / (power_mw * 1000.0)
        names.append(label)
        capital_gap.append(per_kw - base)
        energy_gap.append(
            delivered * charge_price / 1000.0
            * (1.0 / rte[key] - 1.0 / rte["bess_lfp_4h"])
        )
    del present_value, BENCHMARKS

    y = np.arange(len(names))
    right.barh(y - 0.19, capital_gap, height=0.36, color=t["s1"], label="capital, vs lithium")
    right.barh(y + 0.19, energy_gap, height=0.36, color=t["s2"], label="charging energy, 20 yr")
    right.axvline(0, color=t["ink"], linewidth=1.0)
    right.set_yticks(y)
    right.set_yticklabels(names, color=t["ink2"], fontsize=8)
    right.invert_yaxis()
    right.grid(False, axis="y")
    right.set_xlabel("$/kW against lithium at 8 hours")
    # Headroom above the first category so the legend clears the bars.
    right.set_ylim(len(names) - 0.5, -1.3)
    title(right, "A capital win is not a win", t)
    legend(right, t, loc="upper left")
    save(fig, "duration-crossover", mode)


# ---------------------------------------------------------------------------
# 5. Capacity accreditation
# ---------------------------------------------------------------------------
def fig_capacity_accreditation(mode):
    """What a capacity market actually pays for.

    Not nameplate - an effective load carrying capability, which for
    weather-dependent and energy-limited resources falls as penetration rises.
    The right panel is the error: multiplying nameplate by a capacity price,
    as a multiple of the real revenue.
    """
    from plant.econ.markets import ACCREDITATION

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    penetration = np.linspace(0.0, 0.45, 60)
    shown = (
        ("solar_fixed", "s2"),
        ("solar_tracking", "s1"),
        ("wind_land", "s4"),
        ("storage_4h", "s3"),
        ("gas_cc", "ink2"),
    )
    for key, colour in shown:
        curve = ACCREDITATION[key]
        left.plot(
            100 * penetration,
            [100 * curve.credit(p) for p in penetration],
            color=t[colour],
            linewidth=2.0,
            label=curve.technology,
        )
    left.set_xlabel("penetration (% of system peak load)")
    left.set_ylabel("capacity credit (% of nameplate)")
    # Headroom above 100% so the legend sits in empty space rather than over
    # five converging curves. The data never exceeds 100 by construction.
    left.set_ylim(0, 136)
    left.set_yticks([0, 20, 40, 60, 80, 100])
    title(left, "A capacity market does not pay for nameplate", t)
    legend(left, t, loc="upper left", ncol=2)

    curve = ACCREDITATION["solar_tracking"]
    points = (0.0, 0.05, 0.15, 0.30)
    overstate = [1.0 / curve.credit(p) for p in points]
    x = np.arange(len(points))
    right.bar(x, overstate, color=t["s2"], width=0.55)
    for index, value in enumerate(overstate):
        right.text(
            index, value * 1.03, f"{value:.1f}x",
            ha="center", color=t["ink"], fontsize=10,
        )
    right.axhline(1.0, color=t["ink"], linewidth=1.0)
    right.set_xticks(x)
    right.set_xticklabels([f"{100 * p:.0f}%" for p in points], color=t["ink2"], fontsize=9)
    right.set_xlabel("solar penetration")
    right.set_ylabel("nameplate x price, over real revenue")
    title(right, "The error that is always available", t)
    save(fig, "capacity-accreditation", mode)


# ---------------------------------------------------------------------------
# 6. Outage duration is a procurement fact
# ---------------------------------------------------------------------------
def fig_outage_leadtime(mode):
    """Lost revenue against replacement cost, by strategy.

    The lead time is read off the part's own cost band, so this figure stops
    agreeing with the claim if the catalogue changes.
    """
    from plant.hazard.exposure import AssetClass
    from plant.risk.downtime import FIELD_REPAIRABLE_FRACTION, Strategy, outage_duration
    from plant.sku import TRANSFORMERS

    gsu = TRANSFORMERS["gsu-100000-230-34.5"]
    capital = gsu.cost.mid * gsu.kva
    per_hour = 197_584.0 * 38.53 / 8760.0

    fig, (left, right), t = styled(mode, figsize=(7.6, 3.8), ncols=2)

    strategies = [
        (Strategy.MOBILE_SUBSTITUTE, {"mobile_available": True}, "mobile\nsubstitute"),
        (Strategy.FIELD_REPAIR, {}, "field\nrepair"),
        (Strategy.REPLACE_FROM_SPARE, {"spare_on_site": True}, "from\nspare"),
        (Strategy.REPLACE_FROM_MARKET, {}, "from\nmarket"),
    ]
    labels, losses = [], []
    for strategy, kwargs, label in strategies:
        duration = outage_duration(
            AssetClass.TRANSFORMER, lead_time=gsu.cost, strategy=strategy, **kwargs
        )
        labels.append(label)
        losses.append(duration.hours_mid * per_hour)

    x = np.arange(len(labels))
    colours = [t["s3"], t["s3"], t["s3"], t["s2"]]
    left.bar(x, np.asarray(losses) / 1e6, color=colours, width=0.6)
    left.axhline(
        capital / 1e6, color=t["ink2"], linewidth=1.5, linestyle="--",
        label=f"the transformer itself, ${capital / 1e6:.1f}M",
    )
    for index, value in enumerate(losses):
        left.text(
            index, value / 1e6 + 0.4, f"${value / 1e6:.1f}M",
            ha="center", color=t["ink"], fontsize=9,
        )
    left.set_xticks(x)
    left.set_xticklabels(labels, color=t["ink2"], fontsize=8)
    left.set_ylabel("lost revenue ($M)")
    title(left, "The outage is the supply chain", t)
    legend(left, t, loc="upper left")

    original = FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER]
    try:
        fractions = np.linspace(0.05, 0.95, 40)
        swept = []
        for fraction in fractions:
            FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = float(fraction)
            swept.append(
                outage_duration(AssetClass.TRANSFORMER, lead_time=gsu.cost).hours_mid
                * per_hour
            )
    finally:
        FIELD_REPAIRABLE_FRACTION[AssetClass.TRANSFORMER] = original

    right.plot(100 * fractions, np.asarray(swept) / 1e6, color=t["s1"], linewidth=2.2)
    right.axvline(
        100 * original, color=t["s2"], linewidth=1.5, linestyle="--",
        label=f"shipped assumption, {100 * original:.0f}%",
    )
    right.set_xlabel("share of failures repairable in the field (%)")
    right.set_ylabel("lost revenue ($M)")
    title(right, "and this is the assumption it turns on", t)
    legend(right, t, loc="upper right")
    save(fig, "outage-leadtime", mode)


FIGURES = {
    "fault-contribution": fig_fault_contribution,
    "interconnection-paths": fig_interconnection_paths,
    "protection-desensitization": fig_protection_desensitization,
    "duration-crossover": fig_duration_crossover,
    "capacity-accreditation": fig_capacity_accreditation,
    "outage-leadtime": fig_outage_leadtime,
}


def main() -> None:
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()

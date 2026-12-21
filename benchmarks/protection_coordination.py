"""What a plant does to protection that was already there and already worked.

The penetration and fault-contribution screens ask whether the plant's
contribution exceeds a fraction of the circuit's duty. A plant can pass both
comfortably and still break the feeder, because the utility's relay measures
only its own share of a downstream fault while the fault itself gets larger.

This script sweeps the plant's position along the feeder and its size, and
reports the extra fault duration in milliseconds — which is the unit the
cable damage curve is written in.

Run with the repository's virtualenv::

    python benchmarks/protection_coordination.py
"""

from __future__ import annotations

import numpy as np

from plant.interconnect.coordination import (
    coordination_study,
    infeed_effect,
    screen_desensitization,
    screen_fuse_saving,
)
from plant.interconnect.fault import PointOfInterconnection, contribution
from plant.interconnect.screens import run_screens
from plant.sku import FUSES, RELAYS
from plant.sku.protection import (
    CurveShape,
    CurveStandard,
    DefiniteTime,
    TimeCurrentCurve,
)
from plant.tech.registry import build

VOLTAGE_KV = 12.47
FEEDER_OHM = 1.30  # about 10 km of 500 kcmil aluminium
POI = PointOfInterconnection(
    voltage_kv=VOLTAGE_KV,
    utility_fault_mva=150.0,
    x_over_r=4.0,
    line_section_peak_mw=8.0,
    line_section_minimum_mw=2.0,
)

# The utility's feeder relay: a very-inverse IEEE curve picked up above peak
# load, which is how a distribution feeder is actually set.
UTILITY_RELAY = TimeCurrentCurve(
    standard=CurveStandard.IEEE,
    shape=CurveShape.VERY_INVERSE,
    pickup_a=600.0,
    time_dial=1.0,
    label="utility feeder 51",
)


def _plant(mw: float):
    """An inverter-coupled plant of the given size at the POI voltage."""
    tech = build("bess_lfp", label=f"{mw:.0f} MW", power_w=mw * 1e6, energy_wh=mw * 4e6)
    return [contribution(tech, voltage_kv=VOLTAGE_KV, current_limit_pu=1.2)]


def main() -> None:
    print(__doc__.split("Run with")[0].strip())
    print()
    print(
        f"{VOLTAGE_KV} kV feeder, {POI.utility_fault_mva:.0f} MVA at the bus, "
        f"{FEEDER_OHM:.2f} ohm end to end."
    )
    print(f"Utility relay: {UTILITY_RELAY.label}, 600 A pickup, TD 1.0, very inverse.")
    print()

    # -- the screens the plant passes --------------------------------------
    plant_mw = 5.0
    result = run_screens(POI, plant_mw, _plant(plant_mw))
    passed = sum(1 for c in result.checks if c.passed)
    print(
        f"A {plant_mw:.0f} MW inverter plant passes {passed} of "
        f"{len(result.checks)} conventional screens."
    )
    for check in result.checks:
        if not check.passed:
            print(f"  fails: {check.name}")
    print()

    # -- and what it does anyway -------------------------------------------
    print("Extra fault duration at a feeder-end fault, by plant size and position:")
    print()
    positions = (0.1, 0.25, 0.5, 0.75, 0.9)
    sizes = (1.0, 2.0, 5.0, 10.0, 20.0)
    header = "   MW  " + "".join(f"{f'{100 * p:.0f}% out':>12}" for p in positions)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for mw in sizes:
        row = f"  {mw:4.0f} "
        for position in positions:
            effect = infeed_effect(
                POI,
                _plant(mw),
                UTILITY_RELAY,
                feeder_ohm=FEEDER_OHM,
                poi_position_pu=position,
            )
            extra = effect.extra_time_s
            cell = "no pickup" if not np.isfinite(extra) else f"+{extra * 1000:.0f} ms"
            row += f"{cell:>12}"
        print(row)
    print()
    print(
        "  Position is how far along the feeder the plant connects. The effect\n"
        "  is largest for a plant near the substation, because the reduction in\n"
        "  relay current scales with the plant-to-fault impedance - a plant\n"
        "  sitting at the fault feeds it locally and the relay never notices."
    )
    print()

    # -- the screen, and where it binds ------------------------------------
    print("Where the desensitization screen starts to bind (plant at 25% out):")
    print()
    print(f"  {'MW':>5}  {'relay sees':>12}  {'fault':>9}  {'t0':>9}  {'t':>9}  {'verdict':>9}")
    print("  " + "-" * 64)
    for mw in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
        effect = infeed_effect(
            POI, _plant(mw), UTILITY_RELAY, feeder_ohm=FEEDER_OHM, poi_position_pu=0.25
        )
        check = screen_desensitization(effect)
        t0 = f"{effect.baseline_time_s:.3f}s"
        t = "never" if not effect.relay_still_picks_up else f"{effect.utility_time_s:.3f}s"
        print(
            f"  {mw:5.0f}  {effect.utility_seen_ka:9.3f} kA  "
            f"{effect.total_fault_ka:6.3f} kA  {t0:>9}  {t:>9}  "
            f"{'pass' if check.passed else 'FAIL':>9}"
        )
    print()

    # -- the full study ----------------------------------------------------
    print("A full study for the 5 MW plant, with the devices it has to live with:")
    print()
    fuse = FUSES["fuse-100k-15kv"].curve()
    plant_relay = TimeCurrentCurve(
        standard=CurveStandard.IEEE,
        shape=CurveShape.MODERATELY_INVERSE,
        pickup_a=350.0,
        time_dial=0.5,
        label="plant interconnection 51",
    )
    relay_sku = RELAYS["relay-interconnection-1547"]
    study = coordination_study(
        POI,
        _plant(5.0),
        utility_relay=UTILITY_RELAY,
        feeder_ohm=FEEDER_OHM,
        poi_position_pu=0.25,
        plant_relay_curve=plant_relay,
        plant_relay_sku=relay_sku,
        downstream_fuse=fuse,
        # A fuse-saving scheme needs the recloser's *fast* curve. Passing
        # the slow feeder relay here would report a failure that is an
        # artefact of the input rather than a finding.
        recloser=DefiniteTime(
            pickup_a=600.0, delay_s=0.05, label="recloser fast curve"
        ),
    )
    print(study.report())
    print()
    # -- where the plant genuinely breaks fuse saving -----------------------
    print()
    print("Where plant infeed actually breaks a fuse-saving scheme:")
    print()
    fast = DefiniteTime(pickup_a=600.0, delay_s=0.05, label="recloser fast curve")
    print(
        f"  The {fuse.label} against a 50 ms fast curve has a crossover at about\n"
        "  726 A: above that the fuse is faster than any fast curve and the\n"
        "  scheme cannot work. A lateral fault just below it is where the\n"
        "  plant decides the outcome."
    )
    print()
    print(
        f"  {'lateral fault':>14}  {'plant':>7}  {'through fuse':>13}  "
        f"{'melt':>8}  {'verdict':>8}"
    )
    print("  " + "-" * 60)
    for base_a in (600.0, 650.0, 700.0):
        for mw in (0.0, 1.0, 2.0, 5.0):
            check, note = screen_fuse_saving(
                fast,
                fuse,
                _plant(mw) if mw else [],
                without_plant_ka=base_a / 1000.0,
            )
            plant_a = 1000.0 * sum(c.at_cycles(0.0) for c in (_plant(mw) if mw else []))
            tag = "pass" if check.passed else "FAIL"
            if note is not None:
                tag = "pre-broken"
            print(
                f"  {base_a:11.0f} A  {mw:5.0f} MW  {base_a + plant_a:10.0f} A  "
                f"{check.limit:7.3f}s  {tag:>8}"
            )
        print()
    one_mw = run_screens(POI, 1.0, _plant(1.0))
    fault_check = next(c for c in one_mw.checks if c.name == "fault contribution")
    print(
        f"  A 1 MW plant is enough. It passes all {len(one_mw.checks)} screens on\n"
        f"  this feeder, with its fault contribution at "
        f"{100 * fault_check.value / fault_check.limit:.0f}% of the threshold\n"
        "  that screen allows. The screens are written for plants large enough\n"
        "  to shift the circuit's fault duty; breaking a fuse-saving scheme\n"
        "  takes a plant far smaller than that, because the scheme turns on a\n"
        "  few tens of amperes at a crossover rather than on the duty."
    )

    # -- the case most plants are actually in -----------------------------
    print()
    print("The same plant whose only protection is its inverters' 1547 settings:")
    print()
    inverter_only = DefiniteTime(
        pickup_a=350.0, delay_s=0.16, label="IEEE 1547 definite time"
    )
    study_1547 = coordination_study(
        POI,
        _plant(5.0),
        utility_relay=UTILITY_RELAY,
        feeder_ohm=FEEDER_OHM,
        poi_position_pu=0.25,
        plant_relay_curve=inverter_only,
        plant_relay_sku=relay_sku,
    )
    pair = study_1547.pairs[0]
    band = pair.miscoordinated_range_a()
    print(
        f"  {pair.upstream_label} over {pair.downstream_label}: "
        + ("coordinates" if band is None else f"miscoordinated {band[0]:,.0f}-{band[1]:,.0f} A")
    )
    print(
        f"  worst margin {pair.worst_margin_s:+.3f} s at "
        f"{pair.worst_current_a:,.0f} A"
    )
    print()
    print(
        "  A flat 0.16 s trip has no curve to be selective against. The utility\n"
        "  relay is slower than that everywhere below its instantaneous, so the\n"
        "  pair coordinates trivially - and that is the problem, not the\n"
        "  solution: the plant trips for every fault on the feeder, including\n"
        "  the ones its own relay should have ridden through, and the utility\n"
        "  sees a generator that disconnects on any disturbance."
    )
    print()
    print(
        "The point: every conventional screen can pass while the feeder's\n"
        "protection quietly stops working. The screens ask about the plant;\n"
        "this asks what the plant does to what was already there."
    )


if __name__ == "__main__":
    main()

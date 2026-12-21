"""The balanced sweep against unbalanced OpenDSS, on the same plant.

Phase 4. This package solves its collection system with a backward-forward
sweep on a radial tree: fast, correct for a balanced three-phase collection
system, and unable to see phases at all. OpenDSS solves the same circuit
unbalanced.

Two questions, and the second is the one worth running:

1. **Do they agree where they should?** On a balanced plant the two are
   modelling the same thing and the answer should be the same. If it is not,
   one of them has a unit error and the exporter is far more likely than
   OpenDSS.

2. **What does the balanced assumption cost when it is wrong?** A plant is
   balanced by design and unbalanced in practice: a pad-mount out of service,
   a blown fuse on one phase of a lateral, an inverter tripped on one leg.
   The balanced solver cannot represent any of those, so the interesting
   number is how far wrong it is when they happen - and whether the error is
   in the optimistic direction, which is the one that matters.

Run with the repository's virtualenv and the dss extra::

    pip install 'plant[dss]'
    python benchmarks/opendss.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from plant.dss.circuit import (  # noqa: E402
    Mode,
    export_circuit,
    phase_currents,
    solve_snapshot,
    timeseries,
    validate_against_hand_calculation,
)


def _design():
    from test_electrical import a_plant  # noqa: PLC0415

    return a_plant()


def main() -> None:
    print(__doc__.split("Run with")[0].strip())
    print()

    # -- the gate ----------------------------------------------------------
    print("The gate: a circuit small enough to check by hand")
    print()
    v = validate_against_hand_calculation()
    print(f"  {'OpenDSS':<34} {v['dss_pu']:.9f} pu")
    print(f"  {'the formula on paper':<34} {v['paper_pu']:.9f} pu   "
          f"off by {v['paper_relative_difference']:.1e}")
    print(f"  {'the phasor fixed point':<34} {v['exact_pu']:.9f} pu   "
          f"off by {v['exact_relative_difference']:.1e}")
    print(f"  {'and sourcebus sits at':<34} {v['source_pu']:.9f} pu   "
          f"a gap of {v['source_impedance_gap']:.1e}")
    print()
    print(
        "  The phasor residual and the source gap are the same number, which is\n"
        "  what says the exporter has no unit error left in it: every remaining\n"
        "  difference is the source's own impedance rather than anything this\n"
        "  package did.\n"
    )
    print(
        "  The paper formula is off by seventy times as much, and not because of\n"
        "  the approximation it makes - dropping the quadrature term is worth\n"
        "  only 5e-6 here. It is the load model. A constant-power load draws more\n"
        "  current as the voltage it caused sags, and the paper formula uses the\n"
        "  current at nominal voltage. That is the error a hand check is for."
    )
    print()

    # -- the export --------------------------------------------------------
    design = _design()
    export = export_circuit(design)
    print("The plant as a circuit")
    print()
    print(f"  {export.describe()}")
    print(f"  {len(export.lines)} commands, {len(export.bus_kv_base)} buses")
    print()

    snapshot = solve_snapshot(export)
    print(f"  {snapshot.describe()}")
    print()

    # -- the quantity that only exists unbalanced --------------------------
    print("What the balanced sweep reports as exactly zero")
    print()
    print(
        "  The package's own solver is a backward-forward sweep on a radial\n"
        "  tree. It is balanced, so it has no phases to be unequal and the\n"
        "  residual current - the vector sum of the three phases, which flows in\n"
        "  the neutral or the earth - is zero by construction rather than by\n"
        "  measurement. Here is what it actually is once one phase is loaded."
    )
    print()
    bus = "feeder-1_f1-pad1"
    line = f"Line.{bus}_span"
    print(f"  {'case':<32} {'a':>8} {'b':>8} {'c':>8} {'residual':>10} {'imbal':>7}")
    print("  " + "-" * 78)
    for label, extra in (
        ("balanced", ()),
        (
            "one phase carrying a lateral",
            (
                f"New Load.unbal bus1={bus}.1 phases=1 conn=wye kv=19.919 "
                "kW=600 pf=0.95 model=1",
            ),
        ),
        (
            "and the same with 1.2 MW",
            (
                f"New Load.unbal bus1={bus}.1 phases=1 conn=wye kv=19.919 "
                "kW=1200 pf=0.95 model=1",
            ),
        ),
    ):
        solve_snapshot(export, extra_commands=extra)
        pc = phase_currents(export, line)
        print(
            f"  {label:<32} {pc['a']:>8.2f} {pc['b']:>8.2f} {pc['c']:>8.2f} "
            f"{pc['residual']:>10.2f} {100 * pc['imbalance']:>6.1f}%"
        )
    print()
    print(
        "  Amperes in the earth, on a plant the balanced solver calls perfectly\n"
        "  symmetric. That number sets the ground-fault relay's pickup, decides\n"
        "  whether a 50N element nuisance-trips, and does not exist in any form\n"
        "  the sweep can produce. It is the whole argument for phase 4."
    )
    print()

    # -- what the balanced solver does get right ---------------------------
    print("And what the balanced solver gets right, so the scope is clear")
    print()
    base_losses = snapshot.total_losses_kw
    _, base_pu = snapshot.worst_pu
    print(f"  {'case':<34} {'losses kW':>10}  {'worst bus':>10}  {'change':>10}")
    print("  " + "-" * 70)
    print(
        f"  {'all six inverters':<34} {base_losses:>10.1f}  "
        f"{base_pu:>10.4f}  {'—':>10}"
    )
    generators = list(export.generation_buses)
    for dropped, label in ((1, "one inverter out"), (3, "half the plant out")):
        dispatch = {}
        for index, generator in enumerate(generators):
            rating = next(
                float(item.split("kW=", 1)[1].split(" ", 1)[0])
                for item in export.lines
                if item.lower().startswith(f"new generator.{generator.lower()} ")
            )
            dispatch[generator] = 0.0 if index < dropped else rating
        result = solve_snapshot(export, dispatch_kw=dispatch)
        _, pu = result.worst_pu
        print(
            f"  {label:<34} {result.total_losses_kw:>10.1f}  {pu:>10.4f}  "
            f"{100 * (result.total_losses_kw / base_losses - 1):>9.1f}%"
        )
    print()
    print(
        "  Losing whole three-phase inverters is balanced, and the sweep models\n"
        "  it correctly: losses fall as I squared R on less current. Nothing\n"
        "  here needs OpenDSS. The case that does is the one above."
    )
    print()

    # -- the three modes ---------------------------------------------------
    print("The performance decision, made at the call site")
    print()
    rng = np.random.default_rng(0)
    hours = np.arange(8760)
    shape = np.clip(np.sin(np.pi * ((hours % 24) - 6) / 12.0), 0.0, None)
    total_rating = sum(
        float(line.split("kW=", 1)[1].split(" ", 1)[0])
        for line in export.lines
        if line.lower().startswith("new generator.")
    )
    year = total_rating * shape * (0.85 + 0.15 * rng.random(hours.size))

    import time

    for mode, schedule, weights, confirm in (
        (Mode.SNAPSHOT, year[12:13], None, False),
        (Mode.REPRESENTATIVE, year[::365], np.full(year[::365].size, 365.0), False),
    ):
        started = time.perf_counter()
        result = timeseries(
            export, schedule, mode=mode,
            weights=weights, confirm_full_year=confirm,
        )
        elapsed = time.perf_counter() - started
        print(
            f"  {str(mode):<16} {result.intervals:>5} intervals  "
            f"{elapsed:>6.2f} s  mean losses {result.total_losses_kw:>7.1f} kW"
        )

    try:
        timeseries(export, year, mode=Mode.FULL_YEAR)
    except ValueError as exc:
        print()
        print("  A full year without saying so is refused:")
        print(f"    {str(exc)[:72]}")
        print(f"    {str(exc)[72:150]}")
    print()
    print(
        "  The representative set is weighted to 8,760 hours, so its mean is\n"
        "  comparable. What it cannot see is sequence: a tap changer hunting or\n"
        "  a battery's state of charge is outside what any representative-day\n"
        "  reduction can answer, however many days it keeps."
    )
    print()
    for note in snapshot.notes:
        print(f"  note: {note}")


if __name__ == "__main__":
    main()

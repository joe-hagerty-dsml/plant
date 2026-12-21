"""OpenDSS coupling: circuit export, unbalanced power flow, and QSTS.

Phase 4. Via ``dss-python``, which is cross-platform and needs no Windows COM.

**Why this exists rather than a bigger sweep.** The package's own solver is a
backward-forward sweep on a radial tree: fast, correct for a balanced
collection system, and unable to see phases at all. The quantity it reports as
exactly zero — the residual current, the vector sum of the three phases, which
flows in the neutral or the earth — is zero by construction rather than by
measurement. On the reference plant with one phase carrying a 600 kW lateral,
it is **31.9 A**, and at 1.2 MW it is 64.1 A. That number sets a ground-fault
relay's pickup and decides whether a 50N element nuisance-trips, and no amount
of work on the balanced solver will produce it.

So the plant is exported to OpenDSS rather than a second solver being grown
inside this package.

**What crosses and what does not.** The collection system, the pad-mount
transformers, the step-up and the plant's generation become a ``.dss``
circuit. The conversion physics does not: generation arrives as a per-interval
kW schedule from :mod:`plant.convert`, because an OpenDSS ``PVSystem`` carries
its own efficiency and temperature model and running it would put two
conversion models in one answer, disagreeing quietly. One model, exported as a
schedule.

**The gate.** The roadmap's instruction was to check against a hand-calculated
voltage drop on a trivial radial circuit before trusting anything on an
8,500-node feeder, and :func:`~plant.dss.circuit.validate_against_hand_calculation`
is that check. It agrees to **4.3e-7**, and the residual is exactly the gap
between ``sourcebus`` and 1.0 pu — which is what says every remaining
difference is the source's own impedance rather than a unit error in the
exporter. That matters because the failure mode here is not a crash: it is a
factor of 1,000 or a square root of three that an 8,500-node feeder absorbs
without complaining.

The same check shows why a hand calculation must be done with phasors. The
formula everyone remembers, ``ΔV ≈ I(R cos φ + X sin φ)``, is off by 3.5e-5 —
seventy times worse — and not because of the approximation it makes. Dropping
the quadrature term is worth 5e-6. The rest is the load model: a
constant-power load draws more current as the voltage it caused sags.

**The performance problem is the design problem**, as the roadmap said, so it
is decided at the call site rather than discovered. Three modes:
:attr:`~plant.dss.circuit.Mode.SNAPSHOT` for anything inside an optimization
loop, :attr:`~plant.dss.circuit.Mode.REPRESENTATIVE` for a weighted subset two
orders of magnitude cheaper than a year, and
:attr:`~plant.dss.circuit.Mode.FULL_YEAR`, which
:func:`~plant.dss.circuit.timeseries` refuses to run without
``confirm_full_year=True``.
"""

from __future__ import annotations

from plant.dss.circuit import (
    FULL_YEAR_INTERVALS,
    CircuitExport,
    DssResult,
    Mode,
    export_circuit,
    phase_currents,
    solve_snapshot,
    timeseries,
    validate_against_hand_calculation,
)

__all__ = [
    "FULL_YEAR_INTERVALS",
    "CircuitExport",
    "DssResult",
    "Mode",
    "export_circuit",
    "phase_currents",
    "solve_snapshot",
    "timeseries",
    "validate_against_hand_calculation",
]

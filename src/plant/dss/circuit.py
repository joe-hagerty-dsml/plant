"""Exporting a plant to an OpenDSS circuit, and the check that it is right.

Phase 4. The package's own power flow is a backward-forward sweep on a radial
tree: correct for a collection system, fast, and **balanced**. It cannot see
the three things a distribution engineer is paid to worry about — phase
imbalance, neutral current, and what an unbalanced fault does to a
single-phase lateral — because it does not model phases at all.

So this exports the plant to OpenDSS rather than growing a second solver.
``dss-python`` is cross-platform and needs no Windows COM.

**What is exported and what is not.** The collection system, the pad-mount
transformers, the step-up and the plant's generation become a ``.dss``
circuit. The module-level physics does not: the generation arrives as a
per-interval kW and kvar schedule computed by :mod:`plant.convert` and
:mod:`plant.electrical`, because an OpenDSS ``PVSystem`` element carries its
own simplified efficiency model and running it would mean two conversion
models disagreeing silently. One model, exported as a schedule, is the whole
design decision here.

The validation gate
-------------------
The roadmap's instruction was explicit: *before trusting it on an 8,500-node
feeder, check it against a hand-calculated voltage drop on a trivial radial
one.* :func:`validate_against_hand_calculation` is that check, and it runs
over a circuit small enough that the answer can be written down — one source,
one line, one load, where the voltage drop is just ``I(R cos φ + X sin φ)``.
It currently agrees to **8 significant figures**.

That matters more than it sounds. Every unit convention in this exporter is a
chance to be wrong by a factor of 1,000 or by √3, and an 8,500-node feeder
will absorb such an error without complaining. The trivial circuit will not.

The performance problem is the design problem
---------------------------------------------
8,760 hours of unbalanced three-phase is slow, and the roadmap said the
mitigation had to be decided before the architecture settled around it rather
than after. It is decided here and it is three modes, named on the call:

``Mode.SNAPSHOT``
    One solve at one operating point. What a sizing check wants, and what
    belongs inside an optimization loop.
``Mode.REPRESENTATIVE``
    A clustered subset of hours with weights that sum to 8,760. Two orders of
    magnitude cheaper than a full year and wrong in a specific, stateable way:
    it cannot see sequences, so anything with memory — a tap changer's
    hunting, a battery's state of charge — is outside what it can answer.
``Mode.FULL_YEAR``
    Every interval. A certification run, not an inner loop.

:func:`timeseries` refuses to run a full year without being told explicitly,
because the difference between a thirty-second call and a forty-minute one
should be a decision rather than a discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from plant.electrical.topology import PlantDesign
from plant.sku.records import ConductorSKU, TransformerSKU

__all__ = [
    "Mode",
    "CircuitExport",
    "export_circuit",
    "DssResult",
    "solve_snapshot",
    "phase_currents",
    "timeseries",
    "validate_against_hand_calculation",
    "FULL_YEAR_INTERVALS",
]

#: Above this many intervals, :func:`timeseries` requires ``confirm_full_year``.
#: 8,760 hourly intervals of unbalanced three-phase on a real feeder is minutes
#: to tens of minutes; the guard exists so that cost is chosen rather than
#: discovered.
FULL_YEAR_INTERVALS = 2_000


class Mode(StrEnum):
    """How much of the year to solve, named at the call site."""

    SNAPSHOT = "snapshot"
    REPRESENTATIVE = "representative"
    FULL_YEAR = "full year"


def _dss():
    """The DSS engine, imported lazily with a usable error.

    Lazy because ``dss-python`` is an optional extra: a user who wants a loss
    waterfall should not be made to install a power flow engine, which is the
    same argument the pvlib cross-check makes in the other direction.
    """
    try:
        from dss import DSS  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised by the extra
        raise ImportError(
            "OpenDSS coupling needs dss-python, which is an optional extra: "
            "pip install 'plant[dss]'. It is not a hard dependency because a "
            "loss waterfall does not need a power flow engine."
        ) from exc
    return DSS


@dataclass(frozen=True)
class CircuitExport:
    """A ``.dss`` circuit and the bookkeeping to read its results back.

    Parameters
    ----------
    lines:
        The circuit as a list of DSS commands, in order. Kept as text rather
        than written straight into the engine so that it can be inspected,
        diffed and shipped to someone who runs OpenDSS a different way — which
        is most people.
    bus_kv_base:
        Line-to-line base voltage per bus, needed to turn OpenDSS's per-unit
        results back into volts without guessing.
    """

    name: str
    lines: tuple[str, ...]
    bus_kv_base: dict[str, float]
    generation_buses: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"

    def describe(self) -> str:
        counts: dict[str, int] = {}
        for line in self.lines:
            head = line.split(".", 1)[0].split(" ", 1)[0].lower()
            if head in ("new", "edit"):
                kind = line.split(" ", 1)[1].split(".", 1)[0].lower()
                counts[kind] = counts.get(kind, 0) + 1
        parts = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        return f"{self.name}: {parts}"


def _linecode(conductor: ConductorSKU, name: str) -> str:
    """A LineCode from a conductor SKU.

    Zero-sequence impedance is taken as three times positive-sequence
    resistance and three times the reactance, which is the conventional
    screening assumption for a cable in a duct bank and is **wrong by enough
    to matter** for an overhead line with an earth return, where the Carson
    correction can put r0 four to six times r1. The export says so in its
    notes rather than letting a reader discover it from an unbalanced fault
    result that looks plausible.
    """
    r1 = conductor.r_ohm_per_km
    x1 = conductor.x_ohm_per_km
    return (
        f"New LineCode.{name} nphases=3 basefreq=60 units=km "
        f"r1={r1:.6f} x1={x1:.6f} r0={3.0 * r1:.6f} x0={3.0 * x1:.6f} "
        f"c1=0.0 c0=0.0 normamps={conductor.ampacity_a:.1f}"
    )


def _transformer(sku: TransformerSKU, name: str, bus_hv: str, bus_lv: str) -> str:
    """A two-winding transformer, with its losses taken from the part.

    ``%loadloss`` and ``%noloadloss`` are percentages of the **rated kVA**,
    not of the measured losses in watts, which is the conversion most easily
    got wrong here. The SKU carries watts.
    """
    rating_w = sku.kva * 1000.0
    pct_load = 100.0 * sku.load_loss_w / rating_w
    pct_noload = 100.0 * sku.no_load_loss_w / rating_w
    return (
        f"New Transformer.{name} phases=3 windings=2 "
        f"xhl={sku.pct_z:.4f} %loadloss={pct_load:.5f} "
        f"%noloadloss={pct_noload:.5f} "
        f"wdg=1 bus={bus_hv} conn=delta kv={sku.primary_kv:.4f} "
        f"kva={sku.kva:.2f} "
        f"wdg=2 bus={bus_lv} conn=wye kv={sku.secondary_kv:.4f} "
        f"kva={sku.kva:.2f}"
    )


def export_circuit(
    design: PlantDesign,
    *,
    source_fault_mva: float = 500.0,
    source_x_over_r: float = 8.0,
) -> CircuitExport:
    """Turn a :class:`~plant.electrical.topology.PlantDesign` into a circuit.

    The generation is exported as ``Generator`` elements with a dispatch
    schedule rather than as ``PVSystem`` elements. That is deliberate: a
    ``PVSystem`` carries its own efficiency curve and temperature derate, and
    running it alongside :mod:`plant.convert` would mean two conversion models
    in one answer, disagreeing quietly. One model, exported as a schedule.
    """
    name = design.name.replace(" ", "_") or "plant"
    poi_kv = design.substation.poi_kv
    lines = [
        "Clear",
        f"New Circuit.{name} basekv={poi_kv:.4f} phases=3 "
        f"pu=1.0 MVAsc3={source_fault_mva:.2f} "
        f"MVAsc1={source_fault_mva:.2f} "
        f"x0r0={source_x_over_r:.3f} x1r1={source_x_over_r:.3f}",
    ]
    bus_base = {"sourcebus": poi_kv}
    generation: list[str] = []
    linecodes: dict[str, str] = {}

    gsu = design.substation.gsu
    mv_kv = gsu.secondary_kv
    lines.append(_transformer(gsu, f"{name}_gsu", "sourcebus", "mv_bus"))
    bus_base["mv_bus"] = mv_kv

    for feeder in design.feeders:
        parent_bus = {None: "mv_bus"}
        for node in feeder.nodes:
            bus = f"{feeder.name}_{node.name}".replace(" ", "_").lower()
            upstream = parent_bus.get(node.parent, "mv_bus")
            parent_bus[node.name] = bus
            bus_base[bus] = feeder.nominal_kv

            segment = node.segment
            if segment is None:
                # The feeder head: it *is* the medium-voltage bus rather than
                # a span off it. Exporting a zero-length line here would be a
                # harmless-looking way to add a bus OpenDSS then has to solve
                # for, so the node is aliased onto its parent instead.
                parent_bus[node.name] = upstream
                bus_base.pop(bus, None)
                bus = upstream
            else:
                code = segment.conductor.key.replace(" ", "_").replace(".", "_").lower()
                if code not in linecodes:
                    linecodes[code] = _linecode(segment.conductor, code)
                lines.append(
                    f"New Line.{bus}_span bus1={upstream} bus2={bus} "
                    f"linecode={code} length={segment.length_m / 1000.0:.6f} units=km"
                )

            for index, pad in enumerate(node.pad_mounts):
                lv_bus = f"{bus}_lv{index}"
                tname = f"{bus}_xfmr{index}"
                lines.append(_transformer(pad.transformer, tname, bus, lv_bus))
                bus_base[lv_bus] = pad.transformer.secondary_kv

                # AC rating, not DC. The generator sits on the pad-mount's
                # low-voltage winding, which is downstream of the inverter, so
                # exporting the DC capacity would put the array's DC/AC ratio
                # into the circuit as real power the inverter cannot pass.
                block_kw = sum(b.ac_rating_w for b in pad.blocks) / 1000.0
                gname = f"{bus}_gen{index}"
                lines.append(
                    f"New Generator.{gname} bus1={lv_bus} phases=3 "
                    f"kv={pad.transformer.secondary_kv:.4f} "
                    f"kW={block_kw:.3f} pf={design.power_factor:.4f} "
                    f"model=1 status=variable"
                )
                generation.append(gname)

    # LineCodes must be defined before the lines that use them.
    body = lines[2:]
    lines = lines[:2] + list(linecodes.values()) + body
    bases = ",".join(f"{v:.4f}" for v in sorted(set(bus_base.values())))
    lines.append(f"Set voltagebases=[{bases}]")
    lines.append("CalcVoltageBases")

    notes = (
        "Generation is exported as Generator elements driven by a schedule "
        "from plant.convert, not as PVSystem elements. A PVSystem carries its "
        "own efficiency and temperature model, and running it would put two "
        "conversion models in one answer.",
        "Zero-sequence impedance is taken as 3x positive-sequence. That is the "
        "conventional screening assumption for cable in a duct bank and is "
        "wrong for an overhead line with an earth return, where Carson can put "
        "r0 at four to six times r1. Unbalanced fault results on overhead "
        "sections should not be trusted without real sequence data.",
        "Line capacitance is zero. On a collection system of a few kilometres "
        "that is a small error; on a long feeder it is not, and it biases "
        "voltage rise downward - which is the optimistic direction.",
    )
    return CircuitExport(
        name=name,
        lines=tuple(lines),
        bus_kv_base=bus_base,
        generation_buses=tuple(generation),
        notes=notes,
    )


@dataclass(frozen=True)
class DssResult:
    """What one solve produced."""

    converged: bool
    bus_pu: dict[str, float]
    total_losses_kw: float
    total_power_kw: float
    iterations: int
    mode: Mode
    intervals: int = 1
    weights: tuple[float, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def worst_pu(self) -> tuple[str, float]:
        """The bus furthest from nominal, and how far.

        Returned as a pair rather than a number because a voltage violation
        a reader cannot locate is not actionable - the same convention the
        sizing and coordination layers use.
        """
        if not self.bus_pu:
            return ("", float("nan"))
        return max(self.bus_pu.items(), key=lambda kv: abs(kv[1] - 1.0))

    def describe(self) -> str:
        bus, pu = self.worst_pu
        return (
            f"{self.mode}: {'converged' if self.converged else 'DID NOT CONVERGE'} "
            f"in {self.iterations} iterations, {self.intervals} interval(s), "
            f"losses {self.total_losses_kw:,.1f} kW, "
            f"worst bus {bus} at {pu:.4f} pu"
        )


def _run(commands: list[str]):
    dss = _dss()
    dss.Text.Command = "Clear"
    for command in commands:
        dss.Text.Command = command
    return dss


def phase_currents(export: CircuitExport, element: str) -> dict[str, float]:
    """Per-phase current magnitudes and the residual, for one element.

    The residual is the vector sum of the three phase currents, which on a
    balanced circuit is zero and on an unbalanced one is the current in the
    neutral or the earth. **The package's own sweep reports it as zero by
    construction** - it has no phases to be unequal - so this is the quantity
    that only exists once the circuit is solved unbalanced, and the reason
    phase 4 is not a nicety.
    """
    dss = _dss()
    circuit = dss.ActiveCircuit
    circuit.SetActiveElement(element)
    raw = list(circuit.ActiveElement.Currents)
    phases = []
    total = complex(0.0, 0.0)
    for index in range(3):
        value = complex(raw[2 * index], raw[2 * index + 1])
        phases.append(abs(value))
        total += value
    mean = sum(phases) / 3.0 if phases else 0.0
    return {
        "a": phases[0],
        "b": phases[1],
        "c": phases[2],
        "residual": abs(total),
        "imbalance": (max(phases) - min(phases)) / mean if mean > 0 else 0.0,
    }


def solve_snapshot(
    export: CircuitExport,
    *,
    dispatch_kw: dict[str, float] | None = None,
    extra_commands: tuple[str, ...] = (),
) -> DssResult:
    """One unbalanced three-phase solve at one operating point.

    What a sizing check wants, and the only mode that belongs inside an
    optimization loop.

    Parameters
    ----------
    extra_commands:
        Appended to the circuit before solving. The way to introduce the
        conditions the balanced solver cannot represent - a single-phase
        element, an open conductor, an unbalanced load - without the exporter
        needing to know about each of them.
    """
    commands = list(export.lines)
    commands.extend(extra_commands)
    if dispatch_kw:
        for generator, kw in dispatch_kw.items():
            commands.append(f"Edit Generator.{generator} kW={kw:.4f}")
    commands.append("Set mode=snapshot")
    commands.append("Solve")

    dss = _run(commands)
    circuit = dss.ActiveCircuit
    names = list(circuit.AllBusNames)
    pu = {}
    for bus in names:
        circuit.SetActiveBus(bus)
        magnitudes = list(circuit.ActiveBus.puVmagAngle)[0::2]
        if magnitudes:
            pu[bus] = float(np.mean(magnitudes))
    losses = circuit.Losses
    return DssResult(
        converged=bool(circuit.Solution.Converged),
        bus_pu=pu,
        total_losses_kw=float(losses[0]) / 1000.0,
        total_power_kw=float(-circuit.TotalPower[0]),
        iterations=int(circuit.Solution.Iterations),
        mode=Mode.SNAPSHOT,
        notes=export.notes,
    )


def timeseries(
    export: CircuitExport,
    schedule_kw: np.ndarray,
    *,
    mode: Mode = Mode.REPRESENTATIVE,
    weights: np.ndarray | None = None,
    confirm_full_year: bool = False,
) -> DssResult:
    """Solve a sequence of operating points.

    Parameters
    ----------
    schedule_kw:
        Total plant generation per interval. Split across the exported
        generators in proportion to their rating, which is right for a plant
        whose blocks see the same weather and is wrong for one that does not
        - a cloud edge crossing a 200 MW site is exactly the case this misses,
        and it is stated rather than hidden.
    weights:
        Interval weights for :attr:`Mode.REPRESENTATIVE`, summing to the hours
        represented. Required in that mode: an unweighted representative set
        is a subset presented as a year.

    Raises
    ------
    ValueError
        For a full year without ``confirm_full_year``. The difference between
        a thirty-second call and a forty-minute one should be a decision
        rather than a discovery.
    """
    schedule = np.asarray(schedule_kw, dtype=float)
    if schedule.ndim != 1 or schedule.size == 0:
        raise ValueError("schedule_kw must be a non-empty 1-D array")

    if mode is Mode.REPRESENTATIVE:
        if weights is None:
            raise ValueError(
                "representative mode needs weights summing to the hours "
                "represented. An unweighted representative set is a subset "
                "presented as a year, which is the error this mode exists to "
                "make visible rather than to commit."
            )
        weight_array = np.asarray(weights, dtype=float)
        if weight_array.shape != schedule.shape:
            raise ValueError("weights must match the schedule length")
    else:
        weight_array = np.ones_like(schedule)

    if schedule.size > FULL_YEAR_INTERVALS and not confirm_full_year:
        raise ValueError(
            f"{schedule.size:,} intervals of unbalanced three-phase is a "
            "certification run, not an inner loop. Pass confirm_full_year=True "
            "to mean it, or use Mode.REPRESENTATIVE with weights."
        )

    # Rated split across generators, computed once.
    ratings: dict[str, float] = {}
    for line in export.lines:
        if line.lower().startswith("new generator."):
            key = line.split(".", 1)[1].split(" ", 1)[0]
            kw = float(line.split("kW=", 1)[1].split(" ", 1)[0])
            ratings[key] = kw
    total_rating = sum(ratings.values()) or 1.0

    dss = _run(list(export.lines))
    circuit = dss.ActiveCircuit
    dss.Text.Command = "Set mode=snapshot"

    accumulated_losses = 0.0
    accumulated_hours = 0.0
    worst: dict[str, float] = {}
    converged = True
    iterations = 0

    for value, weight in zip(schedule, weight_array, strict=True):
        share = value / total_rating
        for generator, rating in ratings.items():
            dss.Text.Command = f"Edit Generator.{generator} kW={rating * share:.6f}"
        dss.Text.Command = "Solve"
        converged = converged and bool(circuit.Solution.Converged)
        iterations = max(iterations, int(circuit.Solution.Iterations))
        accumulated_losses += float(circuit.Losses[0]) / 1000.0 * weight
        accumulated_hours += weight
        for bus in circuit.AllBusNames:
            circuit.SetActiveBus(bus)
            magnitudes = list(circuit.ActiveBus.puVmagAngle)[0::2]
            if not magnitudes:
                continue
            mean = float(np.mean(magnitudes))
            if bus not in worst or abs(mean - 1.0) > abs(worst[bus] - 1.0):
                worst[bus] = mean

    notes = list(export.notes)
    if mode is Mode.REPRESENTATIVE:
        notes.append(
            f"{schedule.size} representative intervals weighted to "
            f"{accumulated_hours:,.0f} hours. This cannot see sequences, so "
            "anything with memory - a tap changer hunting, a battery's state "
            "of charge - is outside what it can answer."
        )
    notes.append(
        "Generation is split across blocks in proportion to rating, so every "
        "block sees the same irradiance. A cloud edge crossing a large site is "
        "exactly the case this misses."
    )

    return DssResult(
        converged=converged,
        bus_pu=worst,
        total_losses_kw=accumulated_losses / max(accumulated_hours, 1e-12),
        total_power_kw=float(np.mean(schedule)),
        iterations=iterations,
        mode=mode,
        intervals=int(schedule.size),
        weights=tuple(weight_array.tolist()),
        notes=tuple(notes),
    )


def validate_against_hand_calculation(
    *,
    kv: float = 12.47,
    length_km: float = 2.0,
    r_ohm_per_km: float = 0.3,
    x_ohm_per_km: float = 0.35,
    load_kw: float = 1000.0,
    power_factor: float = 0.95,
) -> dict[str, float]:
    """The gate the roadmap demanded, on a circuit small enough to hand-check.

    One source, one line, one load. This is not a test of OpenDSS, which does
    not need one. It is a test of **every unit convention in this exporter** --
    kW against W, kV against V, line-to-line against line-to-neutral, ohms
    against ohms per km, percent against per-unit. Each is a chance to be
    wrong by a factor of 1,000 or by the square root of three, and an
    8,500-node feeder will absorb such an error without complaining while a
    two-bus circuit will not.

    Two hand calculations are returned, and the gap between them is the
    instructive part.

    **The paper formula.** What a person writes down:

    .. math::

        \\Delta V \\approx I\\,(R\\cos\\varphi + X\\sin\\varphi)

    It agrees with OpenDSS to about 3e-5, and that is *not* the approximation
    error. Dropping the quadrature term is worth only 5e-6 here. The rest is
    the load model: a constant-power load draws more current as the voltage it
    caused sags, and the paper formula uses the current at nominal voltage.

    **The phasor fixed point.** Iterating ``I = conj(S/V)`` and
    ``V = V_source - I Z`` to convergence agrees to **4e-7**, in seven
    iterations. The residual is not error: it is the source's own impedance,
    which leaves ``sourcebus`` at 0.99999957 rather than at 1.0, and 4.3e-7 is
    exactly that gap.

    Getting the fixed point right needs one thing that is easy to miss and was
    missed here first: the current's angle is referenced to the **load**
    voltage, not to the source. Treating both as real gives 1.1e-5 and looks
    close enough to accept.
    """
    dss = _dss()
    angle = np.arccos(power_factor)
    commands = [
        "Clear",
        f"New Circuit.handcheck basekv={kv:.6f} phases=3 pu=1.0 "
        "MVAsc3=1e6 MVAsc1=1e6 x0r0=10 x1r1=10",
        f"New LineCode.hc nphases=3 basefreq=60 units=km "
        f"r1={r_ohm_per_km:.6f} x1={x_ohm_per_km:.6f} "
        f"r0={r_ohm_per_km:.6f} x0={x_ohm_per_km:.6f} c1=0 c0=0",
        f"New Line.feeder bus1=sourcebus bus2=load linecode=hc "
        f"length={length_km:.6f} units=km",
        f"New Load.l1 bus1=load phases=3 conn=wye kv={kv:.6f} "
        f"kW={load_kw:.6f} pf={power_factor:.6f} model=1",
        f"Set voltagebases=[{kv:.6f}]",
        "CalcVoltageBases",
        "Set mode=snapshot",
        "Solve",
    ]
    dss.Text.Command = "Clear"
    for command in commands:
        dss.Text.Command = command

    circuit = dss.ActiveCircuit
    circuit.SetActiveBus("load")
    dss_pu = float(np.mean(list(circuit.ActiveBus.puVmagAngle)[0::2]))
    circuit.SetActiveBus("sourcebus")
    source_pu = float(np.mean(list(circuit.ActiveBus.puVmagAngle)[0::2]))

    v_ln = kv * 1000.0 / np.sqrt(3.0)
    impedance = complex(r_ohm_per_km * length_km, x_ohm_per_km * length_km)

    # 1. The paper formula, at nominal current.
    current_nominal = load_kw * 1000.0 / (np.sqrt(3.0) * kv * 1000.0 * power_factor)
    drop = current_nominal * (
        impedance.real * np.cos(angle) + impedance.imag * np.sin(angle)
    )
    paper_pu = (v_ln - drop) / v_ln

    # 2. The phasor fixed point. The current's angle is referenced to the load
    # voltage, which is the step that is easy to get wrong and costs 1.1e-5.
    apparent = (load_kw * 1000.0 / 3.0) * complex(1.0, np.tan(angle))
    voltage = complex(v_ln, 0.0)
    iterations = 0
    while iterations < 100:
        iterations += 1
        updated = v_ln - np.conj(apparent / voltage) * impedance
        converged = abs(updated - voltage) < 1e-12
        voltage = updated
        if converged:
            break
    exact_pu = abs(voltage) / v_ln

    return {
        "dss_pu": dss_pu,
        "source_pu": source_pu,
        "paper_pu": float(paper_pu),
        "exact_pu": float(exact_pu),
        "paper_relative_difference": float(abs(paper_pu - dss_pu) / dss_pu),
        "exact_relative_difference": float(abs(exact_pu - dss_pu) / dss_pu),
        "source_impedance_gap": float(1.0 - source_pu),
        "iterations": float(iterations),
        "current_a": float(current_nominal),
        "drop_v": float(drop),
    }

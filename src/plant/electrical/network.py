"""Power flow on a radial collection circuit, by backward-forward sweep.

The MV collection system is the part SAM represents as a single number. What
it actually is: forty pad-mounts injecting into a tree of buried cable, with
the voltage at each tap rising above nominal because the power flows the
wrong way up a circuit that was designed for load, and the current in each
segment the sum of everything downstream of it.

**The algorithm is a backward-forward sweep, and the reason is the topology.**
A radial network has no loops, so every segment carries exactly the sum of the
injections below it. That makes the flow solvable in two passes instead of by
inverting an admittance matrix: walk the tree leaves-to-root accumulating
power, then root-to-leaves propagating voltage. Repeat twice and the losses,
which depend on the voltages the first pass did not yet know, have converged.
For an 8,760-hour year over a 40-node feeder this is arithmetic on forty
arrays rather than 8,760 matrix factorizations.

**Voltage rise, not voltage drop.** On a load feeder, voltage falls with
distance. On a generation feeder it rises, and the far end is the high one.
That matters because IEEE 1547 and ANSI C84.1 set a ceiling as well as a
floor, and the binding constraint on a long PV collection circuit at noon is
the upper one. :func:`solve_feeder` reports the extreme in both directions and
which node it occurred at, because "4.3% high at pad 17 in hour 3,412" is
actionable and "1.02 pu maximum" is not.

**Real power only, for losses.** Reactive flow changes the current and
therefore the ``I²R``, and it is carried for exactly that reason; it does not
dissipate. The loss reported per segment is ``3 I² R`` for the three phases,
with ``I`` the per-phase magnitude.

What this is not: an unbalanced three-phase solver. See the note in
:mod:`plant.electrical.topology`, and phase 4 of ``docs/ROADMAP.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.electrical.topology import Feeder

__all__ = ["SegmentFlow", "FeederFlow", "solve_feeder"]

SQRT3 = float(np.sqrt(3.0))


@dataclass(frozen=True)
class SegmentFlow:
    """What one span of conductor carried, and what it cost.

    Parameters
    ----------
    node, parent:
        The span's ends, named so a report can say where.
    current_a:
        Per-phase magnitude, per hour.
    loss_w:
        ``3 I² R`` at the conductor temperature used.
    loading:
        Current as a fraction of the conductor's ampacity. Above 1.0 the
        segment is overloaded; the solver reports it rather than limiting
        it, because a model that silently curtails to respect a thermal
        rating is reporting the output of a different plant.
    """

    node: str
    parent: str
    current_a: np.ndarray
    loss_w: np.ndarray
    loading: np.ndarray


@dataclass(frozen=True)
class FeederFlow:
    """A solved feeder: what reached the collection bus, and what did not.

    Parameters
    ----------
    delivered_w:
        Real power arriving at the collection bus, per hour.
    injected_w:
        Real power the pad-mounts put in, per hour. ``injected - delivered``
        is the conductor loss, by construction.
    loss_w:
        Total ``I²R`` across every segment, per hour.
    voltage_pu:
        ``node -> per-unit voltage magnitude``, per hour. 1.0 is the
        collection bus, which is held at nominal: the bus voltage is set by
        the GSU tap and the transmission system, not by the feeder.
    segments:
        Per-span detail.
    """

    delivered_w: np.ndarray
    injected_w: np.ndarray
    loss_w: np.ndarray
    voltage_pu: dict[str, np.ndarray]
    segments: tuple[SegmentFlow, ...]

    @property
    def max_voltage_pu(self) -> float:
        return max(float(np.max(v)) for v in self.voltage_pu.values())

    @property
    def min_voltage_pu(self) -> float:
        return min(float(np.min(v)) for v in self.voltage_pu.values())

    def worst_node(self) -> tuple[str, float]:
        """The node and value of the largest excursion from nominal.

        Largest in either direction, because on a generation feeder the
        binding constraint is usually the high side and a report that only
        looks for sag will find nothing wrong with a circuit that is 5%
        over at noon.
        """
        worst_name, worst_value = "", 1.0
        for name, series in self.voltage_pu.items():
            local = series[int(np.argmax(np.abs(series - 1.0)))]
            if abs(local - 1.0) > abs(worst_value - 1.0):
                worst_name, worst_value = name, float(local)
        return worst_name, worst_value

    @property
    def max_loading(self) -> float:
        return max((float(np.max(s.loading)) for s in self.segments), default=0.0)


def solve_feeder(
    feeder: Feeder,
    injection_w: dict[str, np.ndarray],
    *,
    power_factor: float = 1.0,
    conductor_temp_c: float = 50.0,
    iterations: int = 3,
) -> FeederFlow:
    """Solve a radial feeder by backward-forward sweep.

    Parameters
    ----------
    feeder:
        The tree. :meth:`~plant.electrical.topology.Feeder.ordered` supplies
        the parent-before-child ordering the sweep needs.
    injection_w:
        ``node name -> real power injected there``, in watts, per hour. A
        node absent from the mapping injects nothing.
    power_factor:
        At the injection points. Lagging or leading is not distinguished
        here: the magnitude is what sets the current and therefore the loss.
        The *sign* matters for voltage rise and is taken as leading
        (absorbing vars) when ``power_factor`` is negative, which is the
        convention an interconnection study uses for a plant asked to help
        with a high-voltage problem.
    conductor_temp_c:
        Applied to every segment. A buried MV circuit is thermally slow and
        sits close to soil temperature for most of the year, so a single
        value is a better approximation here than on the DC side, where the
        conductor is in air and in conduit.
    iterations:
        Sweeps. The first pass computes flows at nominal voltage, the second
        corrects them with the voltages the first produced, and the third
        confirms. The correction is second-order — losses are a per cent of
        throughput and voltages move a per cent — so three is generous.

    Returns
    -------
    FeederFlow
        With losses and voltages. Real power is conserved by construction:
        ``injected - delivered == loss`` to float precision, which
        ``tests/test_electrical.py`` asserts.
    """
    ordered = feeder.ordered()
    base_v = feeder.nominal_kv * 1000.0

    shape = next(iter(injection_w.values())).shape if injection_w else (1,)
    zeros = np.zeros(shape)

    injections = {n.name: np.asarray(injection_w.get(n.name, zeros), float) for n in ordered}

    # Reactive injection from the commanded power factor. tan(arccos(pf)) is
    # the var-per-watt ratio; the sign follows the sign of power_factor.
    pf = abs(power_factor)
    tan_phi = float(np.sqrt(max(1.0 - pf * pf, 0.0)) / pf)
    q_sign = -1.0 if power_factor < 0 else 1.0

    impedance = {
        n.name: (n.segment.impedance_ohm(conductor_temp_c) if n.segment else 0j)
        for n in ordered
    }

    voltage = {n.name: np.full(shape, base_v) for n in ordered}
    segment_p = {n.name: zeros.copy() for n in ordered}
    segment_q = {n.name: zeros.copy() for n in ordered}
    segment_i = {n.name: zeros.copy() for n in ordered}
    segment_loss = {n.name: zeros.copy() for n in ordered}

    children: dict[str, list[str]] = {n.name: [] for n in ordered}
    for node in ordered:
        if node.parent is not None:
            children[node.parent].append(node.name)

    for _ in range(max(1, iterations)):
        # --- backward: accumulate flows from the leaves inward -----------
        for node in reversed(ordered):
            p = injections[node.name].copy()
            q = injections[node.name] * tan_phi * q_sign
            for child in children[node.name]:
                p = p + segment_p[child]
                q = q + segment_q[child]

            z = impedance[node.name]
            if node.segment is None:
                segment_p[node.name] = p
                segment_q[node.name] = q
                continue

            # Current from the power leaving this node toward its parent,
            # evaluated at the voltage the previous forward pass gave.
            v = np.maximum(voltage[node.name], 1.0)
            current = np.hypot(p, q) / (SQRT3 * v)
            loss_p = 3.0 * current**2 * z.real
            loss_q = 3.0 * current**2 * z.imag

            segment_i[node.name] = current
            segment_loss[node.name] = loss_p
            # Generation, not load: the power flows from here toward the
            # collection bus, so what arrives at the parent is what left
            # here *minus* what the span burned on the way. Writing this
            # with the load convention's plus sign is the classic way to
            # make a collection model report more energy than the array
            # produced.
            segment_p[node.name] = p - loss_p
            segment_q[node.name] = q - loss_q

        # --- forward: propagate voltages outward -------------------------
        for node in ordered:
            if node.parent is None:
                voltage[node.name] = np.full(shape, base_v)
                continue
            z = impedance[node.name]
            parent_v = voltage[node.parent]
            p = segment_p[node.name]
            q = segment_q[node.name]
            # The standard approximate drop along a span carrying P + jQ:
            # ΔV ≈ (P R + Q X) / V, evaluated at the sending end. Here P is
            # positive flowing *out* of the node toward the bus, so the
            # node sits above its parent and the sign comes out as a rise -
            # which is the behaviour that makes the far end of a generation
            # feeder the high-voltage end rather than the low one.
            with np.errstate(divide="ignore", invalid="ignore"):
                delta = (p * z.real + q * z.imag) / np.maximum(parent_v, 1.0)
            voltage[node.name] = parent_v + delta

    root = next(n for n in ordered if n.parent is None)
    delivered = segment_p[root.name]
    injected = sum(injections.values())
    loss = sum(segment_loss.values())

    segments = tuple(
        SegmentFlow(
            node=node.name,
            parent=node.parent or "",
            current_a=segment_i[node.name],
            loss_w=segment_loss[node.name],
            loading=segment_i[node.name] / max(node.segment.conductor.ampacity_a, 1.0),
        )
        for node in ordered
        if node.segment is not None
    )

    return FeederFlow(
        delivered_w=delivered,
        injected_w=injected,
        loss_w=loss,
        voltage_pu={name: v / base_v for name, v in voltage.items()},
        segments=segments,
    )

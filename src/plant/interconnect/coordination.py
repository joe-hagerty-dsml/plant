"""What the plant does to protection that was already there and already worked.

The screens in :mod:`plant.interconnect.screens` ask whether the plant's fault
contribution exceeds a fraction of the circuit's duty. That question is
necessary and it is not the interesting one, because a plant can pass it
comfortably and still break the feeder's protection. This module is the
interesting one.

**The infeed effect.** For a fault downstream of the point of
interconnection, the plant and the utility source both feed it. The utility's
substation relay measures only *its own* contribution, not the total. So the
fault current in the faulted section goes **up** while the current the relay
sees goes **down**, and the relay — whose time dial was set years ago against
a study with no plant in it — operates *slower* than that study predicted.
The damage curve it was protecting does not care that the relay is confused.

This is called desensitization, reduced reach, or protection blinding
depending on which textbook, and it is the single most common way a DER
interconnection breaks a feeder that passed every penetration screen. The
quantity is a current divider and the arithmetic is simple. What is not
simple, and what this module is for, is that the consequence is measured in
**seconds of extra fault duration**, which has to be read off the relay's
actual time-current curve rather than inferred from the current ratio. A 20%
reduction in measured current at a point on a very-inverse curve where the
multiple of pickup is already high costs almost nothing; the same 20% near
pickup can double the clearing time or push the relay off its curve entirely.

**Sympathetic tripping** is the mirror image. For a fault on an *adjacent*
feeder out of the same bus, the plant feeds current back through its own
feeder towards the bus — backwards through its own relay. A relay without
directional supervision sees that as a forward fault on its own circuit and
trips a healthy feeder. The remedy is a directional element (ANSI 67), and
``plant.sku.protection`` knows which relays have one, which is why this
module can ask the catalogue rather than assume.

**Fuse saving stops working.** A recloser set to operate fast and clear
temporary faults before a downstream fuse melts depends on the fuse seeing
the current the recloser study assumed. Plant infeed raises the current
through the fuse without raising what the recloser sees, which is exactly
the direction that defeats the scheme: the fuse melts on a temporary fault
that the recloser would have cleared, and a momentary outage becomes a truck
roll.

What this module deliberately does not do
-----------------------------------------
It does not return a verdict. Every function here reports a **margin** — in
seconds, in amperes, or in multiples of pickup — because "coordination fails
between 600 A and 4 kA" is actionable and "fails" is not. That is the same
convention as :mod:`plant.electrical.sizing` and :mod:`plant.sku.protection`,
and it is the reason those modules compose.

References
----------
IEEE Std 1547-2018. *Standard for Interconnection and Interoperability of
Distributed Energy Resources with Associated Electric Power Systems
Interfaces*.

IEEE Std 242-2001 (the Buff Book). *Recommended Practice for Protection and
Coordination of Industrial and Commercial Power Systems*.

Girgis, A., Brahma, S. (2001). "Effect of distributed generation on
protective device coordination in distribution system." *Large Engineering
Systems Conference on Power Engineering*, 115-119.

Kauhaniemi, K., Kumpulainen, L. (2004). "Impact of distributed generation on
the protection of distribution networks." *IEE Developments in Power System
Protection*, 315-318.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.electrical.sizing import Check
from plant.interconnect.fault import FaultContribution, PointOfInterconnection
from plant.sku.protection import (
    CTI_RELAY_FUSE,
    CTI_RELAY_RELAY,
    CoordinationResult,
    FuseCurve,
    coordination,
)
from plant.sku.records import RelaySKU

__all__ = [
    "InfeedEffect",
    "infeed_effect",
    "screen_desensitization",
    "screen_sympathetic_tripping",
    "screen_fuse_saving",
    "CoordinationStudy",
    "coordination_study",
    "DESENSITIZATION_LIMIT_S",
    "DESENSITIZATION_LIMIT_FRACTION",
]

#: How much extra fault duration counts as a finding, in seconds. Not a
#: standard — no standard states one — but a defensible threshold: 100 ms is
#: six cycles, which is the difference between a fault cleared within the
#: cable's short-circuit withstand and one that is not, for a typical
#: 35 kV feeder cable at its damage curve.
DESENSITIZATION_LIMIT_S = 0.10

#: And as a fraction, because a relay already sitting at 2 s does not care
#: about 100 ms while one at 150 ms does. Both limits are reported and the
#: binding one is whichever is tighter.
DESENSITIZATION_LIMIT_FRACTION = 0.25


@dataclass(frozen=True)
class InfeedEffect:
    """The current divider at a downstream fault, and what it costs.

    Parameters
    ----------
    total_fault_ka:
        Current in the faulted section, which is what the *equipment* at the
        fault experiences and what the fuse or cable damage curve is read
        against.
    utility_seen_ka:
        Current through the utility's relay, which is what *decides when it
        operates*. The gap between these two is the whole problem.
    without_plant_ka:
        What the relay saw before the plant existed — the current its
        settings were chosen against.
    utility_time_s, baseline_time_s:
        Relay operating time with and without the plant, read off the
        relay's curve rather than scaled from the currents.
    """

    total_fault_ka: float
    utility_seen_ka: float
    without_plant_ka: float
    plant_ka: float
    utility_time_s: float
    baseline_time_s: float
    relay_label: str

    @property
    def desensitization(self) -> float:
        """How much of the fault current the relay no longer sees.

        ``1 - utility_seen / without_plant``. Zero when the plant is at the
        substation and the relay sees everything; rises as the plant moves
        out the feeder.
        """
        if self.without_plant_ka <= 0:
            return 0.0
        return max(0.0, 1.0 - self.utility_seen_ka / self.without_plant_ka)

    @property
    def extra_time_s(self) -> float:
        """Additional seconds the fault stays on the system.

        The number that matters. Infinite when the plant pushes the relay
        below its pickup entirely, which is not a hypothetical — it is what
        happens when a strong plant sits near the end of a long feeder with
        a relay set close to load.
        """
        return self.utility_time_s - self.baseline_time_s

    @property
    def relay_still_picks_up(self) -> bool:
        return np.isfinite(self.utility_time_s)

    def describe(self) -> str:
        if not self.relay_still_picks_up:
            return (
                f"{self.relay_label}: plant infeed drops the relay current from "
                f"{self.without_plant_ka:.2f} kA to {self.utility_seen_ka:.2f} kA, "
                "below pickup. The relay no longer operates for this fault at "
                "all."
            )
        return (
            f"{self.relay_label}: {self.without_plant_ka:.2f} kA -> "
            f"{self.utility_seen_ka:.2f} kA seen ({100 * self.desensitization:.0f}% "
            f"desensitized) while the fault itself rises to "
            f"{self.total_fault_ka:.2f} kA. Clearing time "
            f"{self.baseline_time_s:.3f} s -> {self.utility_time_s:.3f} s "
            f"(+{self.extra_time_s * 1000:.0f} ms)."
        )


def infeed_effect(
    poi: PointOfInterconnection,
    contributions: list[FaultContribution],
    utility_relay,
    *,
    feeder_ohm: float,
    poi_position_pu: float = 0.5,
    fault_distance_pu: float = 1.0,
    cycles: float = 0.0,
    ct_ratio: float = 1.0,
) -> InfeedEffect:
    """The current divider at a fault downstream of the plant.

    Parameters
    ----------
    feeder_ohm:
        Positive-sequence impedance magnitude of the whole feeder, substation
        to end. Required, with no default, because this is the quantity the
        answer scales with and a default would be a guess at the one input
        that matters. :mod:`plant.sku.passive` has per-km values; a 10 km
        run of 500 kcmil aluminium is about 1.3 ohm.
    poi_position_pu:
        Where the plant connects, as a fraction of the feeder from the
        substation.
    fault_distance_pu:
        Where the fault is, on the same scale. Must be beyond the plant: a
        fault *upstream* of the plant is a different problem, because there
        the plant contributes through the relay rather than around it, and
        the screens for that are interrupting duty and sympathetic tripping
        rather than desensitization.

    Notes
    -----
    The derivation. With the source behind ``Zs``, the relay at the
    substation, ``Z1`` from relay to plant and ``Z2`` from plant to fault,
    and the plant modelled as a current source ``Ip`` at its bus — which is
    the right model for an inverter, since it is current-limited and holds
    that limit regardless of terminal voltage — nodal analysis at the plant
    bus gives

    .. math::

        I_{relay} = I_{u0} - I_p \\frac{Z_2}{Z_s + Z_1 + Z_2}

        I_{fault} = I_{u0} + I_p \\frac{Z_s + Z_1}{Z_s + Z_1 + Z_2}

    where :math:`I_{u0}` is the fault current with no plant present. The two
    satisfy KCL at the plant bus by construction, and the reduction in relay
    current grows with the **plant-to-fault** impedance, which is the
    standard reach-reduction result: a plant sitting right at the fault feeds
    it locally and does not desensitize the relay at all, while a plant close
    to the substation offsets the source's contribution most effectively.

    Magnitudes are used rather than phasors. That is what a screening study
    does: the angle between an inverter's current-limited contribution and a
    utility source's is typically under 30 degrees, which costs under 4% on
    the sum, and the direction of the error is conservative for the fault
    current. A detailed study uses the complex network, and this function
    says so rather than implying otherwise.
    """
    if feeder_ohm <= 0.0:
        raise ValueError(
            "feeder_ohm must be positive. It has no default because the "
            "desensitization scales with it, and guessing the one input that "
            "decides the answer is worse than refusing."
        )
    if not 0.0 <= poi_position_pu < fault_distance_pu <= 1.0:
        raise ValueError(
            f"need 0 <= poi_position_pu ({poi_position_pu}) < "
            f"fault_distance_pu ({fault_distance_pu}) <= 1. A fault upstream "
            "of the plant is a different problem: there the plant contributes "
            "through the relay rather than around it, and the screens are "
            "interrupting duty and sympathetic tripping instead."
        )

    z_source = abs(poi.source_impedance_ohm)
    z_to_poi = feeder_ohm * poi_position_pu
    z_poi_to_fault = feeder_ohm * (fault_distance_pu - poi_position_pu)
    z_total = z_source + z_to_poi + z_poi_to_fault

    # Fault current with no plant: the whole path in series.
    base_kv = poi.voltage_kv
    without_plant_ka = base_kv / (np.sqrt(3.0) * z_total)

    plant_ka = sum(c.at_cycles(cycles) for c in contributions)
    downstream_share = z_poi_to_fault / z_total
    relay_ka = max(0.0, without_plant_ka - plant_ka * downstream_share)
    total_ka = without_plant_ka + plant_ka * (1.0 - downstream_share)

    baseline_time = float(
        utility_relay.operating_time_s(
            np.asarray(without_plant_ka * 1000.0 / ct_ratio)
        )
    )
    relay_time = float(
        utility_relay.operating_time_s(np.asarray(relay_ka * 1000.0 / ct_ratio))
    )

    return InfeedEffect(
        total_fault_ka=total_ka,
        utility_seen_ka=relay_ka,
        without_plant_ka=without_plant_ka,
        plant_ka=plant_ka,
        utility_time_s=relay_time,
        baseline_time_s=baseline_time,
        relay_label=getattr(utility_relay, "label", "utility relay"),
    )


def screen_desensitization(effect: InfeedEffect) -> Check:
    """Extra fault duration caused by plant infeed, against a limit.

    Reported in **seconds**, not as a current ratio, because the seconds are
    what the cable damage curve and the equipment withstand are stated in.
    The limit is whichever of the absolute and proportional thresholds binds,
    since a relay already at 2 s does not care about 100 ms and one at 150 ms
    very much does.
    """
    if not effect.relay_still_picks_up:
        return Check(
            name="protection desensitization",
            value=float("inf"),
            limit=DESENSITIZATION_LIMIT_S,
            units="s",
            upper=True,
            why=(
                "plant infeed drops the utility relay below pickup for a "
                "feeder-end fault, so the fault is not cleared by that relay "
                "at all and falls to backup protection or to nothing"
            ),
        )
    proportional = DESENSITIZATION_LIMIT_FRACTION * effect.baseline_time_s
    limit = min(DESENSITIZATION_LIMIT_S, proportional)
    return Check(
        name="protection desensitization",
        value=effect.extra_time_s,
        limit=limit,
        units="s",
        upper=True,
        why=(
            "the utility relay measures only its own share of a downstream "
            "fault, so it operates slower than the study that set it assumed "
            "while the current in the faulted section is higher - the fault "
            "stays on the system longer against a damage curve that has not "
            "moved"
        ),
    )


def screen_sympathetic_tripping(
    relay: RelaySKU | None,
    contributions: list[FaultContribution],
    *,
    feeder_pickup_a: float,
    cycles: float = 0.0,
) -> Check:
    """Whether the plant can trip a healthy feeder, and whether it is stopped.

    For a fault on an adjacent feeder off the same bus, the plant feeds
    backwards through its own relay. A non-directional overcurrent element
    cannot tell that from a forward fault and trips the healthy circuit.

    The check is in two parts and both matter: does the reverse current
    *exceed pickup* (if not, the question is moot), and does the relay have
    the directional element (ANSI 67) that resolves it. This is where the
    catalogue earns its place — ``relay.missing(67)`` is a fact about the
    firmware, not an assumption.
    """
    reverse_a = 1000.0 * sum(c.at_cycles(cycles) for c in contributions)
    if relay is not None and not relay.missing(67):
        return Check(
            name="sympathetic tripping",
            value=0.0,
            limit=1.0,
            units="multiple of pickup",
            upper=True,
            why=(
                f"{relay.key} has a directional element (ANSI 67), which "
                "supervises the overcurrent function and resolves reverse "
                "infeed into an adjacent-feeder fault"
            ),
        )
    missing = "no relay specified" if relay is None else f"{relay.key} lacks ANSI 67"
    return Check(
        name="sympathetic tripping",
        value=reverse_a / feeder_pickup_a if feeder_pickup_a > 0 else float("inf"),
        limit=1.0,
        units="multiple of pickup",
        upper=True,
        why=(
            f"{missing}, so reverse current into an adjacent-feeder fault "
            "looks the same as a forward fault on this one and trips a healthy "
            "circuit. A directional element is the remedy and it is a "
            "procurement decision, not a setting"
        ),
    )


def screen_fuse_saving(
    recloser,
    fuse: FuseCurve,
    contributions: list[FaultContribution],
    *,
    without_plant_ka: float,
    cycles: float = 0.0,
) -> tuple[Check, str | None]:
    """Whether a fuse-saving scheme survives the plant's infeed.

    Fuse saving depends on the recloser operating fast enough to clear a
    temporary fault before the downstream fuse begins to melt. Plant infeed
    raises the current through the fuse without raising what the recloser
    sees, which is precisely the direction that breaks the scheme: the fuse
    melts on a fault the recloser would have cleared, and what should have
    been a momentary outage becomes a permanent one and a truck roll.

    Returns the check **and a note**, because the first version of this
    function could not tell a scheme the plant broke from one that was
    already broken. Fuse saving has a crossover current above which the fuse
    is faster than any recloser fast curve — typically a few hundred to a
    couple of thousand amperes — and above it the scheme does not work with
    or without a plant. Blaming the plant for that is wrong, so the baseline
    is evaluated too and the note says which case this is.
    """
    plant_ka = sum(c.at_cycles(cycles) for c in contributions)
    fuse_current_a = 1000.0 * (without_plant_ka + plant_ka)
    recloser_current_a = 1000.0 * without_plant_ka

    melt_with = float(fuse.min_melt_s(np.asarray(fuse_current_a)))
    melt_without = float(fuse.min_melt_s(np.asarray(recloser_current_a)))
    clear = float(recloser.operating_time_s(np.asarray(recloser_current_a)))

    already_broken = clear + CTI_RELAY_FUSE > melt_without
    note = None
    if already_broken:
        note = (
            f"Fuse saving already fails at this current without the plant: "
            f"the {fuse.label or 'fuse'} melts in {melt_without * 1000:.0f} ms "
            f"against a {clear * 1000:.0f} ms recloser fast curve. Every fuse-"
            "saving scheme has a crossover current above which the fuse is "
            "faster than any fast curve, and this study point is above it. "
            "The plant is not the cause; check the scheme at a lateral fault "
            "current rather than a feeder-end one."
        )

    return (
        Check(
            name="fuse saving",
            value=clear + CTI_RELAY_FUSE,
            limit=melt_with,
            units="s",
            upper=True,
            why=(
                "plant infeed raises the current through the fuse without "
                "raising what the recloser measures, so the fuse can melt on a "
                "temporary fault the recloser was meant to clear - a momentary "
                "outage becomes a permanent one"
            ),
        ),
        note,
    )


@dataclass(frozen=True)
class CoordinationStudy:
    """Everything the protection layer has to say about one interconnection."""

    infeed: InfeedEffect
    checks: tuple[Check, ...]
    pairs: tuple[CoordinationResult, ...]
    notes: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks) and all(
            p.coordinates for p in self.pairs
        )

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def report(self) -> str:
        lines = ["Protection coordination", "=" * 23, ""]
        lines.append(self.infeed.describe())
        lines.append("")
        for check in self.checks:
            mark = "pass" if check.passed else "FAIL"
            lines.append(
                f"  [{mark}] {check.name}: {check.value:.3f} vs "
                f"{check.limit:.3f} {check.units}"
            )
            if not check.passed:
                lines.append(f"         {check.why}")
        if self.pairs:
            lines.append("")
            lines.append("  Device pairs:")
            for pair in self.pairs:
                band = pair.miscoordinated_range_a()
                if band is None:
                    lines.append(
                        f"    [pass] {pair.upstream_label} over "
                        f"{pair.downstream_label}: worst margin "
                        f"{pair.worst_margin_s:.3f} s at "
                        f"{pair.worst_current_a:,.0f} A"
                    )
                else:
                    lines.append(
                        f"    [FAIL] {pair.upstream_label} over "
                        f"{pair.downstream_label}: miscoordinated from "
                        f"{band[0]:,.0f} A to {band[1]:,.0f} A"
                    )
        if self.notes:
            lines.append("")
            for note in self.notes:
                lines.append(f"  note: {note}")
        return "\n".join(lines)


def coordination_study(
    poi: PointOfInterconnection,
    contributions: list[FaultContribution],
    *,
    utility_relay,
    feeder_ohm: float,
    poi_position_pu: float = 0.5,
    plant_relay_curve=None,
    plant_relay_sku: RelaySKU | None = None,
    downstream_fuse: FuseCurve | None = None,
    recloser=None,
    fault_distance_pu: float = 1.0,
    feeder_pickup_a: float = 600.0,
    cycles: float = 0.0,
) -> CoordinationStudy:
    """The protection half of an interconnection application.

    Composes the infeed calculation, the three screens, and a
    :func:`plant.sku.protection.coordination` run for every device pair that
    was supplied. Pairs that were not supplied are not silently passed — they
    appear in ``notes`` as unchecked, because a coordination study with an
    unexamined pair is not a coordination study.
    """
    effect = infeed_effect(
        poi,
        contributions,
        utility_relay,
        feeder_ohm=feeder_ohm,
        poi_position_pu=poi_position_pu,
        fault_distance_pu=fault_distance_pu,
        cycles=cycles,
    )

    checks = [screen_desensitization(effect)]
    checks.append(
        screen_sympathetic_tripping(
            plant_relay_sku,
            contributions,
            feeder_pickup_a=feeder_pickup_a,
            cycles=cycles,
        )
    )

    notes: list[str] = []
    pairs: list[CoordinationResult] = []

    if plant_relay_curve is not None:
        pairs.append(
            coordination(
                utility_relay,
                plant_relay_curve,
                interval_s=CTI_RELAY_RELAY,
            )
        )
    else:
        notes.append(
            "No plant relay curve supplied, so utility-to-plant coordination "
            "was not checked. That pair is the one the utility will ask about "
            "first."
        )

    if downstream_fuse is not None:
        pairs.append(
            coordination(
                utility_relay,
                downstream_fuse,
                interval_s=CTI_RELAY_FUSE,
            )
        )
        if recloser is not None:
            fuse_check, fuse_note = screen_fuse_saving(
                recloser,
                downstream_fuse,
                contributions,
                without_plant_ka=effect.without_plant_ka,
                cycles=cycles,
            )
            checks.append(fuse_check)
            if fuse_note is not None:
                notes.append(fuse_note)
        else:
            notes.append(
                "A downstream fuse was supplied without a recloser, so fuse "
                "saving was not evaluated. If the feeder has no recloser there "
                "is no fuse-saving scheme to break, which is worth confirming "
                "rather than assuming."
            )
    else:
        notes.append(
            "No downstream fuse supplied. Most distribution feeders have "
            "several, and plant infeed affects every one of them."
        )

    notes.append(
        f"Evaluated at {cycles:.0f} cycles, plant at "
        f"{100 * poi_position_pu:.0f}% and fault at "
        f"{100 * fault_distance_pu:.0f}% of a {feeder_ohm:.2f} ohm feeder. The feeder-end "
        "fault is the worst case for desensitization; a close-in fault is the "
        "worst case for interrupting duty, and that is a different screen."
    )
    notes.append(
        "Currents are added arithmetically, which is conservative for the "
        "fault and slightly optimistic for the utility's share. A detailed "
        "study uses the complex network."
    )

    return CoordinationStudy(
        infeed=effect,
        checks=tuple(checks),
        pairs=tuple(pairs),
        notes=tuple(notes),
    )

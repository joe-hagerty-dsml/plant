"""The interconnection screens, each with the margin on it.

A utility's fast-track or supplemental review runs a plant through a fixed
list of tests. Passing them all means a study is not required; failing one
means the application drops into a full impact study, which costs months and
money. So what an applicant needs is not a verdict but a **margin on every
screen**, because "fails the penetration screen by 3%" is a project you fix by
building 97% as much, and "fails by 60%" is a project at the wrong location.

That is the same shape as a string sizing check, and it reuses the same type:
a value, a limit, a direction and a reason. The question really is the same
question.

**On the screen numbering.** FERC's Small Generator Interconnection
Procedures, California Rule 21, New York's SIR and every other state analogue
test substantially the same things in a different order with different
numbers, and the numbering has changed between revisions of each. So the
screens here are named for *what they test* rather than numbered, every
threshold is a parameter with the common value as its default, and
:class:`Jurisdiction` carries the sets that differ. A library that hardcoded
"Screen 2" would be wrong somewhere immediately and silently.

**What a screen is not.** Passing every screen means no study is required; it
does not mean the interconnection is free. The equipment the requirements
imply is :mod:`plant.interconnect.equipment`, and it is frequently the larger
number.

References
----------
FERC Order No. 792 (2013), *Small Generator Interconnection Agreements and
Procedures*, which set the current fast-track eligibility and screens.

California Public Utilities Commission, Electric Rule 21, section F.

IEEE Std 1547-2018, clause 4 (voltage and frequency ride-through categories)
and clause 6 (interconnection protection).

ANSI C84.1-2020, for the service voltage ranges the voltage screens test.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from plant.electrical.sizing import Check
from plant.interconnect.fault import (
    FaultContribution,
    PointOfInterconnection,
    short_circuit_ratio,
)

__all__ = [
    "Jurisdiction",
    "ScreenResult",
    "screen_penetration",
    "screen_fault_contribution",
    "screen_stiffness",
    "screen_voltage_rise",
    "screen_voltage_fluctuation",
    "screen_transformer_configuration",
    "screen_network_secondary",
    "screen_system_strength",
    "run_screens",
    "IEEE1547Category",
    "ride_through_category",
]


class Jurisdiction(StrEnum):
    """Whose screens to run. They test the same things with different numbers."""

    FERC = "FERC Order 792 fast track"
    RULE_21 = "California Rule 21"
    NY_SIR = "New York SIR"
    GENERIC = "generic"


#: Penetration threshold as a fraction of line-section annual peak load. 15%
#: is the FERC and Rule 21 figure; New York's SIR and several utilities use
#: a higher bar where a supplemental review is available.
PENETRATION_FRACTION: dict[Jurisdiction, float] = {
    Jurisdiction.FERC: 0.15,
    Jurisdiction.RULE_21: 0.15,
    Jurisdiction.NY_SIR: 0.15,
    Jurisdiction.GENERIC: 0.15,
}

#: Fault-contribution threshold as a fraction of the circuit's existing
#: short-circuit duty.
FAULT_FRACTION: dict[Jurisdiction, float] = {
    Jurisdiction.FERC: 0.10,
    Jurisdiction.RULE_21: 0.10,
    Jurisdiction.NY_SIR: 0.10,
    Jurisdiction.GENERIC: 0.10,
}


@dataclass(frozen=True)
class ScreenResult:
    """Every screen, the binding one, and what failing costs.

    Parameters
    ----------
    checks:
        One per screen, in the order they are conventionally applied.
    jurisdiction:
        Whose thresholds were used, carried because the same plant passes in
        one jurisdiction and fails in another and a result without it is
        unquotable.
    """

    checks: tuple[Check, ...]
    jurisdiction: Jurisdiction
    notes: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def binding(self) -> Check:
        return min(self.checks, key=lambda c: c.margin)

    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def report(self) -> str:
        head = f"interconnection screens: {self.jurisdiction}"
        lines = [head, "-" * len(head)]
        lines.extend(c.line() for c in self.checks)
        lines.append("")
        if self.passed:
            lines.append(
                f"all screens pass; binding is {self.binding.name} at "
                f"{100 * self.binding.margin:+.1f}%"
            )
        else:
            lines.append(
                f"{len(self.failures())} screen(s) fail; a full impact study "
                "would be required"
            )
            for check in self.failures():
                lines.append(f"  {check.name}: {check.why}")
        lines.extend(f"  note: {note}" for note in self.notes)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# The screens
# --------------------------------------------------------------------------


def screen_penetration(
    poi: PointOfInterconnection,
    plant_mw: float,
    *,
    jurisdiction: Jurisdiction = Jurisdiction.FERC,
    fraction: float | None = None,
) -> Check:
    """Aggregate generation against a fraction of line-section peak load.

    The oldest and bluntest screen, and the one most plants fail. Its logic
    is that generation below a modest fraction of load cannot reverse the
    flow on the circuit, so none of the consequences of reverse flow need to
    be studied. That logic is weak — it says nothing about *when* the load
    peaks relative to the generation — which is why several jurisdictions
    now allow a supplemental review against *minimum* load instead, and why
    :func:`screen_voltage_rise` tests the thing this screen is a proxy for.
    """
    limit = fraction if fraction is not None else PENETRATION_FRACTION[jurisdiction]
    if poi.line_section_peak_mw <= 0:
        raise ValueError(
            "the penetration screen needs the line section peak load, which the "
            "utility supplies with the system impedance. Without it the screen "
            "cannot be run and should be reported as not run rather than passed."
        )
    aggregate = plant_mw + poi.existing_generation_mw
    return Check(
        name="penetration vs peak load",
        value=aggregate,
        limit=limit * poi.line_section_peak_mw,
        units="MW",
        upper=True,
        why=(
            "aggregate generation exceeds the fraction of line-section peak "
            "load that the fast track assumes cannot reverse flow; the "
            "application drops to a supplemental review or a full study"
        ),
    )


def screen_fault_contribution(
    poi: PointOfInterconnection,
    contributions: list[FaultContribution],
    *,
    jurisdiction: Jurisdiction = Jurisdiction.FERC,
    fraction: float | None = None,
    cycles: float = 0.0,
) -> Check:
    """Plant fault contribution against a fraction of the circuit's duty.

    **This is the screen the technology choice decides.** The threshold is
    typically 10% of the existing short-circuit duty, and an inverter-based
    plant contributes 1.1 to 1.5 times its rated current while a synchronous
    machine of the same rating contributes four to seven times. The same
    megawatts therefore pass or fail depending on what is making them, which
    is the single clearest example of why a plant model cannot treat
    technology as a detail.

    Evaluated at fault inception by default, which is the sub-transient
    value and the conservative one.
    """
    limit = fraction if fraction is not None else FAULT_FRACTION[jurisdiction]
    plant_ka = sum(c.at_cycles(cycles) for c in contributions)
    return Check(
        name="fault contribution",
        value=plant_ka,
        limit=limit * poi.utility_fault_ka,
        units="kA",
        upper=True,
        why=(
            "the plant raises the circuit's fault duty by more than the screen "
            "allows, so existing switchgear ratings and utility protection "
            "settings have to be restudied"
        ),
    )


def screen_stiffness(
    poi: PointOfInterconnection,
    contributions: list[FaultContribution],
    *,
    minimum_ratio: float = 10.0,
) -> Check:
    """The line-section stiffness ratio: utility duty over plant contribution.

    The other side of the fault screen, and the one usually written as "the
    10x screen". Expressed as a ratio rather than a percentage because that
    is how the requirement is written, and because the reciprocal framing
    makes the asymmetry between technologies easier to see: a stiffness of 30
    is an inverter plant nobody will ask about and a stiffness of 4 is a
    synchronous machine that will get a study.
    """
    plant_ka = sum(c.sub_transient_ka for c in contributions)
    if plant_ka <= 0:
        raise ValueError("no plant fault contribution given")
    return Check(
        name="line section stiffness",
        value=poi.utility_fault_ka / plant_ka,
        limit=minimum_ratio,
        units="x",
        upper=False,
        why=(
            "the plant is large relative to the circuit's strength, so its "
            "contribution materially changes fault levels and protection "
            "coordination along the feeder"
        ),
    )


def screen_voltage_rise(
    poi: PointOfInterconnection,
    plant_mw: float,
    *,
    power_factor: float = 1.0,
    limit_fraction: float = 0.05,
) -> Check:
    """Steady-state voltage rise at the point, against ANSI C84.1 Range A.

    What the penetration screen is a crude proxy for, tested directly. The
    rise is ``(P R + Q X) / V²`` in per unit through the source impedance,
    and the binding condition is **minimum** load with the plant at full
    output, not peak load — which is exactly the case the penetration screen
    does not look at.

    A plant exporting at unity power factor into a resistive distribution
    circuit raises voltage; the same plant absorbing vars does not, which is
    why the power factor is an argument and why a utility asking for 0.95
    absorbing is asking for something that costs real energy (see
    :mod:`plant.electrical`, where the extra current shows up as ``I²R``).
    """
    impedance = poi.source_impedance_ohm
    net_mw = plant_mw - poi.line_section_minimum_mw
    tan_phi = float(np.sqrt(max(1.0 - power_factor**2, 0.0)) / abs(power_factor))
    sign = -1.0 if power_factor < 0 else 1.0
    net_mvar = net_mw * tan_phi * sign

    rise_pu = (
        net_mw * impedance.real + net_mvar * impedance.imag
    ) / poi.voltage_kv**2

    return Check(
        name="steady-state voltage rise",
        value=abs(rise_pu),
        limit=limit_fraction,
        units="pu",
        upper=True,
        why=(
            "voltage at the point of common coupling leaves the ANSI C84.1 "
            "Range A service band at minimum load, which affects every "
            "customer on the circuit and is not fixed by anything on the "
            "plant side except absorbing vars or a smaller plant"
        ),
    )


def screen_voltage_fluctuation(
    poi: PointOfInterconnection,
    plant_mw: float,
    *,
    limit_fraction: float = 0.03,
) -> Check:
    """Voltage step on the plant starting or tripping.

    A plant that trips off at full output steps the circuit voltage by its
    output through the source impedance. 3% is the common flicker limit for
    an infrequent step; 5% appears where the step is rare. For an
    inverter-based plant the step is also the *fastest* event on the circuit,
    which is what makes it a flicker question rather than a regulation one.
    """
    impedance = poi.source_impedance_ohm
    step_pu = plant_mw * abs(impedance) / poi.voltage_kv**2
    return Check(
        name="voltage step on trip",
        value=step_pu,
        limit=limit_fraction,
        units="pu",
        upper=True,
        why=(
            "losing the plant steps the circuit voltage by more than the "
            "flicker limit, which customers see as a visible dip"
        ),
    )


def screen_transformer_configuration(
    poi: PointOfInterconnection,
    *,
    plant_winding_grounded: bool,
    limit_overvoltage_pu: float = 1.25,
) -> Check:
    """Grounding compatibility: the ground-fault overvoltage question.

    The screen that is substantive and gets treated as paperwork. On an
    effectively grounded utility circuit, a plant transformer with an
    ungrounded primary becomes an *ungrounded source* when the utility
    breaker opens for a ground fault. The two unfaulted phases then rise
    toward line-to-line voltage — about 1.73 pu — against arresters and
    insulation rated for about 1.25, and equipment fails all along the
    feeder, not at the plant.

    This is a pass/fail with a physical consequence rather than a
    coordination margin, so the "value" reported is the overvoltage the
    configuration would produce and the limit is what the insulation
    tolerates.
    """
    if poi.effectively_grounded and not plant_winding_grounded:
        overvoltage = float(np.sqrt(3.0))
        why = (
            "an ungrounded plant source on an effectively grounded circuit "
            "produces about 1.73 pu on the unfaulted phases when the utility "
            "breaker opens for a ground fault; arresters and insulation along "
            "the whole feeder are rated for about 1.25"
        )
    else:
        overvoltage = 1.0
        why = "grounding is compatible; no ground-fault overvoltage mechanism"
    return Check(
        name="transformer grounding",
        value=overvoltage,
        limit=limit_overvoltage_pu,
        units="pu",
        upper=True,
        why=why,
    )


def screen_network_secondary(poi: PointOfInterconnection) -> Check:
    """Whether the point is on a network secondary, which fails outright.

    Not a margin: reverse power through a network protector is what the
    protector exists to prevent, and it will open. A plant on a spot or area
    network needs either a dedicated transformer off the network or a
    minimum-import relay scheme, both of which are equipment rather than
    settings. Reported as a check so that it appears in the same list, with
    a value of 1 for a network and 0 for a radial circuit.
    """
    on_network = poi.network_type != "radial"
    return Check(
        name="network secondary",
        # A boolean dressed as a margin: the limit sits between the two
        # possible values so that passing reads as +100% and failing as
        # -100%, rather than dividing by a zero limit and reporting nan.
        value=1.0 if on_network else 0.0,
        limit=0.5,
        units="",
        upper=True,
        why=(
            "the point is on a network secondary, where export trips the "
            "network protectors; this is not a margin that can be closed by "
            "resizing the plant"
        ),
    )


def screen_system_strength(
    poi: PointOfInterconnection,
    plant_mw: float,
    *,
    inverter_based: bool,
    minimum_scr: float = 3.0,
) -> Check:
    """Short-circuit ratio, for an inverter-based plant only.

    Below about 3 an inverter-based plant may be unable to control voltage
    stably; below 2 it very likely cannot without grid-forming control or a
    synchronous condenser — which is equipment, and expensive.

    For a synchronous machine the metric is close to meaningless: the machine
    contributes to the very strength being measured, so a pumped-hydro scheme
    at an SCR of 1.5 is a different and far less alarming situation than a PV
    plant at the same number. The function therefore takes the flag and
    returns a trivially passing check rather than a misleading number.
    """
    ratio = short_circuit_ratio(poi, plant_mw)
    if not inverter_based:
        return Check(
            name="system strength (SCR)",
            value=float("inf"),
            limit=minimum_scr,
            units="x",
            upper=False,
            why=(
                "not applicable to a synchronous resource, which contributes "
                "to the strength the metric measures"
            ),
        )
    return Check(
        name="system strength (SCR)",
        value=ratio,
        limit=minimum_scr,
        units="x",
        upper=False,
        why=(
            "the grid is weak at this point relative to the plant, so an "
            "inverter-based resource may not hold voltage stably; the remedy "
            "is grid-forming control or a synchronous condenser, both of which "
            "are equipment"
        ),
    )


def run_screens(
    poi: PointOfInterconnection,
    plant_mw: float,
    contributions: list[FaultContribution],
    *,
    jurisdiction: Jurisdiction = Jurisdiction.FERC,
    inverter_based: bool = True,
    plant_winding_grounded: bool = True,
    power_factor: float = 1.0,
) -> ScreenResult:
    """Run every screen and return them all with their margins.

    Every screen is run even after one fails, because an applicant needs to
    know everything that is wrong rather than the first thing — a plant that
    fails only the penetration screen is resized and resubmitted, and one
    that also fails grounding and system strength is at the wrong point on
    the system.
    """
    checks = [
        screen_network_secondary(poi),
        screen_penetration(poi, plant_mw, jurisdiction=jurisdiction),
        screen_fault_contribution(poi, contributions, jurisdiction=jurisdiction),
        screen_stiffness(poi, contributions),
        screen_voltage_rise(poi, plant_mw, power_factor=power_factor),
        screen_voltage_fluctuation(poi, plant_mw),
        screen_transformer_configuration(
            poi, plant_winding_grounded=plant_winding_grounded
        ),
        screen_system_strength(poi, plant_mw, inverter_based=inverter_based),
    ]
    notes = [
        "Passing every screen means no study is required. It does not mean the "
        "interconnection is free; see plant.interconnect.equipment.",
        f"Thresholds are {jurisdiction} defaults and differ by jurisdiction and "
        "by revision.",
    ]
    if poi.line_section_minimum_mw <= 0:
        notes.append(
            "No minimum line-section load given, so the voltage-rise screen "
            "was run against zero load, which is the conservative bound rather "
            "than the real one."
        )
    return ScreenResult(
        checks=tuple(checks), jurisdiction=jurisdiction, notes=tuple(notes)
    )


# --------------------------------------------------------------------------
# IEEE 1547 categories
# --------------------------------------------------------------------------


class IEEE1547Category(StrEnum):
    """Performance categories, which are not one classification but two.

    IEEE 1547-2018 has **separate** category systems for voltage and
    frequency ride-through (Category I, II, III) and for voltage regulation
    capability (Category A, B). A plant is assigned one of each, and a
    utility asking for "Category II" has said nothing about the reactive
    requirement. Conflating them is common and is why the two are separate
    enumerations here rather than one.
    """

    RIDE_THROUGH_I = "ride-through I"
    RIDE_THROUGH_II = "ride-through II"
    RIDE_THROUGH_III = "ride-through III"
    REGULATION_A = "regulation A"
    REGULATION_B = "regulation B"


def ride_through_category(
    *, bulk_system_relevant: bool, penetration_fraction: float
) -> IEEE1547Category:
    """Which ride-through category a utility is likely to assign.

    Category III is for resources whose loss matters to bulk system
    stability; Category II for significant distribution penetration;
    Category I is the floor. The assignment is the utility's to make and this
    is the rule of thumb it usually follows — stated as a heuristic rather
    than a lookup, because the actual criterion is the utility's own planning
    judgement and a library that claimed otherwise would be inventing
    authority.
    """
    if bulk_system_relevant:
        return IEEE1547Category.RIDE_THROUGH_III
    if penetration_fraction >= 0.15:
        return IEEE1547Category.RIDE_THROUGH_II
    return IEEE1547Category.RIDE_THROUGH_I

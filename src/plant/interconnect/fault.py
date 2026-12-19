"""What the plant contributes to a fault, which depends on what the plant is.

This is the calculation the whole technology layer was built to feed, and the
one place where "it's all just megawatts" fails hardest.

**A synchronous machine and an inverter of the same rating are not the same
interconnection problem.** A 100 MW pumped-hydro scheme with a sub-transient
reactance of 0.22 pu contributes about 4.5 times its rated current into a
close-in fault, and sustains something near 3 times it for several cycles
while the field decays. A 100 MW inverter-based plant contributes 1.1 to 1.5
times rated current and stops — not because of impedance, but because the
converter's current controller refuses to exceed its limit, which is a
software decision rather than a physical one.

Those two numbers differ by a factor of three to four, and almost everything
an interconnecting utility cares about turns on them:

- whether existing switchgear can still interrupt the fault,
- whether the utility's protection can still detect a fault the plant is now
  feeding into,
- whether the plant passes the fault-contribution screen at all.

So :func:`contribution` dispatches on
:attr:`~plant.tech.base.Capability.INVERTER_BASED`, and refuses to guess for
a technology that declares neither capability.

**The decay matters and is carried.** A synchronous machine's contribution
falls from sub-transient through transient to synchronous over a few hundred
milliseconds, and *which* of those a study uses depends on what it is
checking: breaker interrupting duty uses the value at contact parting,
typically 3 to 5 cycles in, and relay pickup uses the sub-transient value. A
model carrying one number cannot answer both, which is why
:class:`FaultContribution` carries the envelope.

**What this is not.** It is a symmetrical-component screening calculation at
one point, not a short-circuit study. It does not do unbalanced faults, does
not model the network beyond a Thevenin equivalent and a series path, and
does not do arc flash. Those need the full network model that phase 4's
OpenDSS coupling brings, and a screening number dressed up as a study is how
an interconnection application gets rejected twice.

References
----------
IEEE Std C37.010-2016, *Application Guide for AC High-Voltage Circuit
Breakers Rated on a Symmetrical Current Basis*, for the multiplying factors
and the contact-parting convention.

IEEE Std 1547-2018, clause 4, and IEEE Std 2800-2022, for inverter-based
resource current-limiting behaviour.

NERC (2017). *Short-Circuit Modeling and System Strength White Paper*, for
why inverter contribution is a control decision rather than an impedance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.tech.base import Capability, Technology

__all__ = [
    "FaultContribution",
    "PointOfInterconnection",
    "contribution",
    "available_fault_current_ka",
    "short_circuit_ratio",
    "SYNCHRONOUS_DECAY_CYCLES",
]

#: Where the sub-transient, transient and synchronous regimes hand over, in
#: 60 Hz cycles. Approximate and conventional: the real decay is a sum of two
#: exponentials with machine-specific time constants, and the three-regime
#: picture is what a screening calculation uses.
SYNCHRONOUS_DECAY_CYCLES = (3.0, 30.0)


@dataclass(frozen=True)
class FaultContribution:
    """What one resource feeds into a fault, over the time it matters.

    Parameters
    ----------
    sub_transient_ka, transient_ka, steady_ka:
        The three regimes. For an inverter-based resource all three are the
        same number, because the current limit does not decay — which is
        itself worth seeing in a table next to a machine that does.
    rated_current_ka:
        For context, so the multiple is readable.
    basis:
        ``"current_limit"`` or ``"sub_transient_reactance"``. Carried
        because the two are different kinds of claim: one is a manufacturer's
        control setting that can be changed in firmware, and the other is a
        property of the iron.
    """

    sub_transient_ka: float
    transient_ka: float
    steady_ka: float
    rated_current_ka: float
    basis: str
    source: str = ""

    @property
    def multiple_of_rated(self) -> float:
        return (
            self.sub_transient_ka / self.rated_current_ka
            if self.rated_current_ka
            else float("nan")
        )

    def at_cycles(self, cycles: float) -> float:
        """Contribution at a stated time after fault inception, in kA.

        Breaker interrupting duty is evaluated at contact parting — three to
        five cycles for a modern breaker — and relay pickup at the
        sub-transient value. Asking for a time rather than a regime is what
        lets a caller use the right one without having to know the regime
        boundaries.
        """
        first, second = SYNCHRONOUS_DECAY_CYCLES
        if cycles < first:
            return self.sub_transient_ka
        if cycles < second:
            return self.transient_ka
        return self.steady_ka

    def describe(self) -> str:
        return (
            f"{self.sub_transient_ka:.2f} kA sub-transient "
            f"({self.multiple_of_rated:.1f}x rated), "
            f"{self.transient_ka:.2f} kA transient, "
            f"{self.steady_ka:.2f} kA steady; basis {self.basis}"
        )


def contribution(
    technology: Technology,
    *,
    voltage_kv: float,
    rated_power_w: float | None = None,
    current_limit_pu: float = 1.2,
    sub_transient_reactance_pu: float | None = None,
    transient_reactance_pu: float | None = None,
    synchronous_reactance_pu: float | None = None,
) -> FaultContribution:
    """Fault contribution of one resource, dispatched on what it is.

    Parameters
    ----------
    voltage_kv:
        Line-to-line voltage at the terminal where the contribution is
        measured.
    current_limit_pu:
        For an inverter-based resource: the converter's current limit as a
        multiple of rated. 1.2 is a common value; IEEE 2800 permits more and
        manufacturers publish 1.1 to 1.5 for the first cycles. **It is a
        control setting, not a physical property**, which is why it is an
        argument and why the result records that it was the basis.
    sub_transient_reactance_pu, transient_reactance_pu,
    synchronous_reactance_pu:
        For a synchronous machine. ``X"d`` is required; the other two default
        to conventional ratios to it (``X'd`` about 1.5 times ``X"d``, ``Xd``
        about 8 times) so that a screening calculation can proceed from the
        one number a machine datasheet always gives.

    Raises
    ------
    ValueError
        When the technology declares neither
        :attr:`~plant.tech.base.Capability.INVERTER_BASED` nor
        :attr:`~plant.tech.base.Capability.SYNCHRONOUS`. There is no
        defensible default: the two answers differ by a factor of three to
        four and picking one silently is the error this function exists to
        prevent.
    """
    power = rated_power_w if rated_power_w is not None else technology.rated_power_w
    if power <= 0 or voltage_kv <= 0:
        raise ValueError("rated power and voltage must be positive")

    rated_ka = power / (np.sqrt(3.0) * voltage_kv * 1e3) / 1e3

    inverter_based = Capability.INVERTER_BASED in technology.capabilities
    synchronous = Capability.SYNCHRONOUS in technology.capabilities

    if inverter_based and synchronous:
        raise ValueError(
            f"{technology.name} declares both INVERTER_BASED and SYNCHRONOUS. "
            "A resource is one or the other at a given terminal; a plant that "
            "is both - a solar-thermal field with a battery, say - is two "
            "resources and should be summed as two."
        )

    if inverter_based:
        limited = rated_ka * current_limit_pu
        return FaultContribution(
            sub_transient_ka=limited,
            transient_ka=limited,
            steady_ka=limited,
            rated_current_ka=rated_ka,
            basis="current_limit",
            source=(
                f"{technology.name}: converter current limit {current_limit_pu:g} pu, "
                "a control setting rather than an impedance"
            ),
        )

    if synchronous:
        if sub_transient_reactance_pu is None or sub_transient_reactance_pu <= 0:
            raise ValueError(
                f"{technology.name} is synchronous, so its fault contribution "
                "comes from X\"d and there is no default for it. A machine "
                "datasheet always gives it; a screening study that guesses is "
                "guessing the number the whole screen turns on."
            )
        x_transient = transient_reactance_pu or 1.5 * sub_transient_reactance_pu
        x_synchronous = synchronous_reactance_pu or 8.0 * sub_transient_reactance_pu
        return FaultContribution(
            sub_transient_ka=rated_ka / sub_transient_reactance_pu,
            transient_ka=rated_ka / x_transient,
            steady_ka=rated_ka / x_synchronous,
            rated_current_ka=rated_ka,
            basis="sub_transient_reactance",
            source=(
                f'{technology.name}: X"d {sub_transient_reactance_pu:g} pu, '
                "a property of the machine"
            ),
        )

    raise ValueError(
        f"{technology.name} declares neither INVERTER_BASED nor SYNCHRONOUS, so "
        "its fault contribution cannot be determined. The two answers differ by "
        "a factor of three to four and there is no defensible default between "
        "them."
    )


@dataclass(frozen=True)
class PointOfInterconnection:
    """The utility side of the connection, as a screening study sees it.

    Parameters
    ----------
    voltage_kv:
        Nominal line-to-line.
    utility_fault_mva:
        Three-phase short-circuit duty the utility publishes at this point,
        before the plant connects. This single number is the Thevenin
        equivalent of everything upstream and is what a utility supplies in
        response to a system impedance request.
    x_over_r:
        Of the utility source. Decides how asymmetric the fault is and
        therefore the momentary duty, which is checked against a breaker's
        close-and-latch rating rather than its interrupting rating.
    line_section_peak_mw:
        Annual peak load of the line section, for the penetration screen.
    line_section_minimum_mw:
        Minimum load, which is the binding case for reverse power flow and
        for the voltage-rise screen — a circuit at 10% of peak with a plant
        at full output is where the voltage goes out of band.
    network_type:
        ``"radial"``, ``"spot_network"`` or ``"area_network"``. A network
        secondary is an automatic fast-track failure in every jurisdiction
        that has the screen, because reverse power through a network
        protector is what the protector exists to prevent.
    effectively_grounded:
        Whether the utility source is effectively grounded at this point.
        Decides whether an ungrounded plant transformer configuration causes
        ground-fault overvoltage, which is the substance of the transformer
        configuration screen.
    """

    voltage_kv: float
    utility_fault_mva: float
    x_over_r: float = 6.0
    line_section_peak_mw: float = 0.0
    line_section_minimum_mw: float = 0.0
    existing_generation_mw: float = 0.0
    network_type: str = "radial"
    effectively_grounded: bool = True

    def __post_init__(self) -> None:
        if self.voltage_kv <= 0 or self.utility_fault_mva <= 0:
            raise ValueError("voltage and fault duty must be positive")
        if self.network_type not in {"radial", "spot_network", "area_network"}:
            raise ValueError(f"unknown network type {self.network_type!r}")

    @property
    def utility_fault_ka(self) -> float:
        """Available fault current from the utility alone."""
        return self.utility_fault_mva / (np.sqrt(3.0) * self.voltage_kv)

    @property
    def source_impedance_ohm(self) -> complex:
        """Thevenin impedance, from the fault duty and the X/R.

        The step a screening study has to take and routinely takes wrong:
        the magnitude follows from ``V²/MVA`` and the split between R and X
        follows from the X/R, and using the magnitude as if it were pure
        reactance understates the resistance that damps the asymmetry.
        """
        magnitude = self.voltage_kv**2 / self.utility_fault_mva
        angle = np.arctan(self.x_over_r)
        return complex(magnitude * np.cos(angle), magnitude * np.sin(angle))

    @property
    def asymmetry_factor(self) -> float:
        """Peak momentary multiplier, from the X/R.

        ``1 + e^(-pi/(X/R))`` times root two, which is the standard
        first-cycle asymmetry. At an X/R of 6 it is about 1.5 and at 20 — a
        stiff transmission bus — it is nearer 1.7, which is why momentary
        duty is checked separately from interrupting duty.
        """
        return float(np.sqrt(2.0) * (1.0 + np.exp(-np.pi / max(self.x_over_r, 0.1))))


def available_fault_current_ka(
    poi: PointOfInterconnection, contributions: list[FaultContribution], *, cycles: float = 0.0
) -> float:
    """Total fault current at the point, utility plus plant, in kA.

    Added arithmetically rather than vectorially, which is the screening
    convention and is conservative: the utility and plant contributions are
    at slightly different angles, so the true sum is a little lower. A
    screening calculation that took the vector sum would be claiming
    knowledge of the angles that a study has and a screen does not.
    """
    plant = sum(c.at_cycles(cycles) for c in contributions)
    return poi.utility_fault_ka + plant


def short_circuit_ratio(
    poi: PointOfInterconnection, plant_mw: float
) -> float:
    """Utility fault duty over plant rating: the system-strength metric.

    Below about 3 the grid is weak at this point and an inverter-based plant
    may be unable to control voltage stably; below 2 it very likely cannot
    without grid-forming control or a synchronous condenser. The metric is
    *only* meaningful for inverter-based resources — a synchronous machine
    contributes to the strength it is being measured against, which is why a
    pumped-hydro scheme at an SCR of 1.5 is a different and much less
    alarming situation than a PV plant at the same number.
    """
    if plant_mw <= 0:
        raise ValueError("plant rating must be positive")
    return poi.utility_fault_mva / plant_mw

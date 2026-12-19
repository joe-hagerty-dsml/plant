"""What every technology has to be able to say, so the plant model can hold any.

The first three phases of this package modelled a PV plant. Everything below
the inverter's AC terminals — the collection network, the transformers, the
interconnection, the loss waterfall — never knew it was PV, and the only thing
that did was :mod:`plant.convert`. This module is the seam that makes that
explicit, so the same electrical, interconnection and economic machinery holds
a battery, a pumped-hydro scheme, a compressed-air cavern or a hydrogen
cogeneration plant.

Three kinds of thing, because they answer different questions:

:class:`Generator` — converts a resource into power. Given forcing, it says
what it can produce. Sun, wind, falling water with no reservoir.

:class:`Store` — holds energy and returns some of it. Given a power command
and a state of charge, it says what actually moves and what the state becomes.
Batteries, pumped hydro, compressed air, flywheels, gravity, metal-air.

:class:`FuelConverter` — converts a fuel into power, and possibly heat. Given
a power command, it says what fuel it burns. Hydrogen fuel cells, hydrogen
turbines, the expansion stage of a diabatic compressed-air plant.

A real plant is often more than one of these at once, and the interesting
cases are the hybrids: a diabatic CAES plant is a Store *and* a FuelConverter,
because the air comes back out of the cavern cold and something has to reheat
it. A hydrogen cogeneration plant is a FuelConverter whose heat output is
half its economics. Those are composed rather than special-cased.

Design decisions that the rest of the package leans on
------------------------------------------------------

**Everything reports at a defined electrical terminal, and says which.** A PV
array reports at its inverter's AC terminals. A pumped-hydro unit reports at
the generator terminals, before the unit transformer. Mixing those up is worth
a per cent and is the kind of error that survives every internal consistency
check, so :attr:`Technology.terminal` is required rather than assumed.

**Efficiency is a function, not a number.** This is the substantive break
with how storage is usually modelled. A round-trip efficiency is a *result* —
of head and flow in a pumped-hydro scheme, of C-rate and cell temperature in a
battery, of cavern pressure in a compressed-air plant. Every :class:`Store`
exposes :meth:`Store.efficiency_at`, and the constant-efficiency approximation
that a dispatch optimizer needs is derived from it by
:meth:`Store.linearize`, which reports what the approximation costs rather
than hiding it.

**Self-discharge is a first-class term.** A lithium pack loses a fraction of a
per cent a month and it rounds to nothing. A liquid-air store boils off, a
flywheel has windage, a thermal store conducts to ambient — for those the
standing loss is the design constraint and the reason the technology is a
poor fit for seasonal duty. A model that carries round-trip efficiency but not
standing loss cannot tell a four-hour asset from a hundred-hour one.

**Nothing here knows about prices.** Dispatch is ``arb``'s, revenue is
``mkt``'s and ``nodal``'s. What this layer owes them is an honest physical
envelope, and what it must not do is decide how to use it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

__all__ = [
    "Terminal",
    "TechKind",
    "Capability",
    "Envelope",
    "StepResult",
    "Technology",
    "Generator",
    "Store",
    "FuelConverter",
    "LinearizedStore",
]


class Terminal(StrEnum):
    """Where a technology's reported power is measured.

    Required on every technology, because the difference between these is
    one to three per cent and is invisible to any check that does not know
    which was meant.
    """

    DC = "dc"
    """DC bus, before any inverter. PV arrays, battery racks, electrolyzers."""

    AC_LV = "ac_lv"
    """Low-voltage AC, after the inverter and before the unit transformer.
    Where a PV block and a grid-forming BESS report."""

    AC_GENERATOR = "ac_generator"
    """Synchronous machine terminals. Pumped hydro, CAES expanders, steam
    turbines in a solar-thermal plant, hydrogen turbines. Distinct from
    ``AC_LV`` because a synchronous machine brings inertia and a very
    different fault contribution, which is what the interconnection screens
    turn on."""

    AC_MV = "ac_mv"
    """Medium-voltage AC, after a unit transformer. Where a packaged skid
    with its own step-up reports."""


class TechKind(StrEnum):
    """The family a technology belongs to, for reporting and for defaults."""

    PV = "photovoltaic"
    SOLAR_THERMAL = "solar_thermal"
    WIND = "wind"
    ELECTROCHEMICAL = "electrochemical"
    METAL_AIR = "metal_air"
    MECHANICAL = "mechanical"
    THERMAL_STORE = "thermal_store"
    PUMPED_HYDRO = "pumped_hydro"
    COMPRESSED_AIR = "compressed_air"
    HYDROGEN = "hydrogen"
    THERMAL_GENERATION = "thermal_generation"


class Capability(StrEnum):
    """What a technology can do, as flags the rest of the model can test.

    These exist because the interconnection screens and the economics ask
    questions that are not about megawatts: whether the resource is
    inverter-based decides how its fault contribution is calculated, whether
    it can black start decides what it is worth to a utility, and whether it
    provides inertia decides whether it helps or hurts a weak grid.
    """

    INVERTER_BASED = "inverter_based"
    """Current-limited in a fault, typically 1.1-1.5 pu, rather than the
    5-7 pu a synchronous machine contributes. This single flag changes the
    short-circuit screen more than any other input."""

    SYNCHRONOUS = "synchronous"
    """Directly coupled rotating mass. Contributes fault current and inertia
    and needs synchronizing equipment."""

    GRID_FORMING = "grid_forming"
    """Can establish voltage and frequency rather than following them."""

    BLACK_START = "black_start"
    """Can start without an external source."""

    INERTIA = "inertia"
    """Contributes rotational or synthetic inertia to frequency response."""

    FAST_FREQUENCY = "fast_frequency"
    """Sub-second power response, which is a different product from
    regulation and is priced separately in several markets."""

    DISPATCHABLE = "dispatchable"
    """Output can be commanded rather than taken as it comes."""

    COGENERATION = "cogeneration"
    """Produces useful heat alongside power, which changes both the
    efficiency accounting and the economics."""

    CONSUMES_FUEL = "consumes_fuel"
    """Needs a fuel stream, so its marginal cost is not zero and its
    emissions are not either."""


@dataclass(frozen=True)
class Envelope:
    """The physical limits a technology can be operated inside, per interval.

    Parameters
    ----------
    p_max_w, p_min_w:
        Discharge and charge limits at the technology's terminal, as
        **signed** power: positive is export, negative is import. A
        generator's ``p_min_w`` is zero or slightly negative for its own
        auxiliaries; a store's is its charge limit.
    ramp_up_w_per_s, ramp_down_w_per_s:
        How fast the limits can be traversed. ``inf`` for an inverter-based
        resource, and emphatically not for a compressed-air expander or a
        hydrogen turbine, where the start time is measured in minutes and is
        the reason the technology cannot serve a regulation signal.
    start_time_s:
        Cold start to minimum stable output. Zero for inverter-based
        resources; 600 s or more for a thermal machine. This is what decides
        whether a technology can sell a ten-minute reserve product.
    min_stable_w:
        Lowest sustainable output above zero. Nonzero for rotating thermal
        plant, which cannot be turned down indefinitely, and zero for
        inverter-based resources, which can.
    """

    p_max_w: np.ndarray
    p_min_w: np.ndarray
    ramp_up_w_per_s: float = float("inf")
    ramp_down_w_per_s: float = float("inf")
    start_time_s: float = 0.0
    min_stable_w: float = 0.0

    def __post_init__(self) -> None:
        if np.any(self.p_max_w < self.p_min_w):
            raise ValueError(
                "p_max_w is below p_min_w somewhere: the envelope is empty, "
                "which is a different thing from the technology being off"
            )
        if self.min_stable_w < 0:
            raise ValueError("min_stable_w cannot be negative")

    def clip(self, command_w: np.ndarray) -> np.ndarray:
        """The nearest achievable power to a command, ignoring ramp and start.

        Ramp and start are history-dependent and belong to whatever is
        stepping the technology through time; this is the instantaneous part.
        """
        return np.clip(np.asarray(command_w, dtype=float), self.p_min_w, self.p_max_w)


@dataclass(frozen=True)
class StepResult:
    """What happened over one interval.

    Parameters
    ----------
    p_terminal_w:
        Signed power at the technology's terminal. Positive is export.
    losses_w:
        Loss by named cause, so the plant waterfall can carry the technology's
        internal losses as its own categories rather than as one number. The
        names are the technology's and are expected to differ between them: a
        pumped-hydro scheme loses energy to penstock friction and turbine
        efficiency, a battery to internal resistance and auxiliary cooling,
        and flattening those into "round-trip loss" throws away the only
        information that distinguishes them.
    state:
        Whatever the technology needs to carry forward — state of charge,
        reservoir level, cavern pressure, temperature. Opaque to callers.
    fuel_w:
        Fuel power consumed, on a higher-heating-value basis. Zero for
        anything that does not burn something.
    heat_w:
        Useful heat delivered. Nonzero only for cogeneration.
    """

    p_terminal_w: np.ndarray
    losses_w: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    fuel_w: np.ndarray | None = None
    heat_w: np.ndarray | None = None

    def total_loss_w(self) -> np.ndarray:
        return sum(self.losses_w.values())


class Technology(ABC):
    """Common identity for anything the plant model can hold."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def kind(self) -> TechKind: ...

    @property
    @abstractmethod
    def terminal(self) -> Terminal: ...

    @property
    @abstractmethod
    def capabilities(self) -> frozenset[Capability]: ...

    @property
    @abstractmethod
    def rated_power_w(self) -> float: ...

    def describe(self) -> str:
        flags = ", ".join(sorted(str(c) for c in self.capabilities))
        return (
            f"{self.name} [{self.kind}]\n"
            f"  {self.rated_power_w / 1e6:,.1f} MW at the {self.terminal} terminal\n"
            f"  {flags}"
        )

    def is_inverter_based(self) -> bool:
        """Whether a fault calculation must treat it as current-limited.

        Asked by :mod:`plant.interconnect` often enough to be worth a method,
        and checked rather than inferred from the kind: a solar-thermal plant
        turns a synchronous machine and a PV plant does not, despite both
        being powered by the sun.
        """
        return Capability.INVERTER_BASED in self.capabilities


class Generator(Technology):
    """Converts a resource into power. Cannot be commanded upward."""

    @abstractmethod
    def envelope(self, forcing: dict[str, np.ndarray]) -> Envelope:
        """What the resource allows, per interval."""

    @abstractmethod
    def step(
        self, forcing: dict[str, np.ndarray], command_w: np.ndarray | None = None
    ) -> StepResult:
        """Produce. ``command_w`` is a curtailment instruction, not a demand."""


class Store(Technology):
    """Holds energy and gives some of it back.

    The interface is deliberately wider than ``power, energy, efficiency``,
    because that triple is what makes every storage technology look the same
    in a model and they are not the same. See :meth:`efficiency_at`.
    """

    @property
    @abstractmethod
    def rated_energy_wh(self) -> float: ...

    @property
    def duration_h(self) -> float:
        """Energy over power. The number that actually classifies a store.

        Two hours is a frequency asset, four is a peaker, a hundred is a
        seasonal one, and the technologies that can reach each are different.
        """
        return self.rated_energy_wh / self.rated_power_w

    @abstractmethod
    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """One-way efficiency at an operating point.

        **The method that justifies this layer existing.** Round-trip
        efficiency is quoted as a constant and is not one:

        - A pumped-hydro scheme's efficiency follows head, and head follows
          reservoir level, so it is a function of state of charge — and the
          function is not symmetric, because a pump and a turbine have
          different curves.
        - A battery's follows C-rate through its internal resistance and
          follows temperature through everything.
        - A compressed-air cavern's follows pressure, which again follows
          state of charge.
        - A flywheel's is nearly constant and its *standing* loss is not.

        Implementations return the one-way efficiency for the sign of
        ``power_w`` given: discharge for positive, charge for negative.
        """

    @abstractmethod
    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """Standing loss at a state of charge, in watts.

        Negligible for lithium, decisive for liquid air and flywheels. A
        model without this term cannot distinguish a technology suited to
        four hours from one suited to a hundred.
        """

    @abstractmethod
    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        """Power limits at a state of charge."""

    @abstractmethod
    def step(
        self,
        command_w: np.ndarray,
        state_of_charge_0: float,
        interval_hours: float,
        **conditions,
    ) -> StepResult:
        """Follow a power command through time, respecting the envelope."""

    def linearize(
        self,
        *,
        state_of_charge: float = 0.5,
        power_fraction: float = 0.5,
        **conditions,
    ) -> LinearizedStore:
        """The constant-efficiency approximation a dispatch optimizer needs.

        ``arb.dispatch`` takes power, energy and two fixed efficiencies,
        which is the right interface for a linear program and the wrong
        model of any real store. This produces that triple from the real
        curves at a stated operating point, **and reports the error**: the
        spread of the true efficiency across the usable range, so a caller
        can see how much the approximation is hiding before trusting a
        dispatch built on it.

        Evaluated at half state of charge and half power by default, which
        is roughly where a cycling asset spends its time, and not where a
        datasheet quotes its headline number.
        """
        soc = np.array([state_of_charge])
        rated = self.rated_power_w
        discharge = float(
            self.efficiency_at(np.array([rated * power_fraction]), soc, **conditions)[0]
        )
        charge = float(
            self.efficiency_at(np.array([-rated * power_fraction]), soc, **conditions)[0]
        )

        # Two sweeps, because the dimension that matters is not the same for
        # every technology and a single one would mis-rank them. Compressed
        # air and iron-air vary with state of charge; pumped hydro and every
        # converter-coupled technology vary with load. Reporting only one
        # would make half of these look constant.
        grid = np.linspace(0.05, 0.95, 19)
        sweep_d = self.efficiency_at(
            np.full(grid.shape, rated * power_fraction), grid, **conditions
        )
        sweep_c = self.efficiency_at(
            np.full(grid.shape, -rated * power_fraction), grid, **conditions
        )
        round_trip = sweep_d * sweep_c

        # The load sweep runs only over the operable range: a machine with a
        # minimum stable output is never asked for less, and sweeping below
        # it would report a spread the plant can never experience.
        envelope = self.envelope(np.array([state_of_charge]), **conditions)
        floor = max(float(envelope.min_stable_w) / rated, 0.1)
        loads = np.linspace(floor, 1.0, 10)
        at_mid = np.array([state_of_charge])
        by_load = np.array(
            [
                float(
                    self.efficiency_at(np.array([rated * f]), at_mid, **conditions)[0]
                    * self.efficiency_at(np.array([-rated * f]), at_mid, **conditions)[0]
                )
                for f in loads
            ]
        )

        return LinearizedStore(
            load_spread=float(np.max(by_load) - np.min(by_load)),
            round_trip_at_rating=float(by_load[-1]),
            operable_from=floor,
            power_w=rated,
            energy_wh=self.rated_energy_wh,
            eta_charge=charge,
            eta_discharge=discharge,
            round_trip_min=float(np.min(round_trip)),
            round_trip_max=float(np.max(round_trip)),
            evaluated_at=(state_of_charge, power_fraction),
            self_discharge_fraction_per_day=float(
                np.mean(self.self_discharge_w(grid, **conditions))
                * 24.0
                / max(self.rated_energy_wh, 1.0)
            ),
        )


@dataclass(frozen=True)
class LinearizedStore:
    """A store flattened into what a dispatch optimizer accepts, with its error.

    Parameters
    ----------
    eta_charge, eta_discharge:
        One-way efficiencies at the evaluation point.
    round_trip_min, round_trip_max:
        The true round-trip efficiency across the usable state-of-charge
        range at the same power. The gap between these is :attr:`spread`.
    load_spread, round_trip_at_rating, operable_from:
        The same question asked of *load* rather than state of charge,
        swept from the minimum stable output upward. For most of these
        technologies this is the larger of the two spreads, and for a
        converter-coupled one it is the only one — so reporting state-of-charge
        dependence alone would make a battery and a flywheel look like
        constants when their part-load behaviour is anything but.
    self_discharge_fraction_per_day:
        Standing loss as a fraction of rated energy per day. ``arb``'s
        dispatch has nowhere to put this, which is itself worth knowing: for
        a technology where it is large, a dispatch optimized without it will
        plan to hold energy it will not have.
    """

    power_w: float
    energy_wh: float
    eta_charge: float
    eta_discharge: float
    round_trip_min: float
    round_trip_max: float
    evaluated_at: tuple[float, float]
    self_discharge_fraction_per_day: float = 0.0
    load_spread: float = 0.0
    round_trip_at_rating: float = 0.0
    operable_from: float = 0.1

    @property
    def round_trip(self) -> float:
        return self.eta_charge * self.eta_discharge

    @property
    def spread(self) -> float:
        """How much round-trip efficiency varies across the usable range.

        A dispatch built on a constant efficiency is wrong by something of
        this order, in a direction that depends on where it chose to cycle.
        Below about 0.02 the constant is defensible; above 0.10 a linear
        program is solving a different problem from the one the plant has.
        """
        return self.round_trip_max - self.round_trip_min

    @property
    def worst_spread(self) -> float:
        """The larger of the state-of-charge and load spreads.

        The number to quote when deciding whether a constant-efficiency
        dispatch is defensible, because a technology only needs to vary in
        one dimension to break it.
        """
        return max(self.spread, self.load_spread)

    def to_arb_spec(self):
        """Build an ``arb.BatterySpec``, importing ``arb`` only if asked.

        Deliberately a method that imports inside itself: ``arb`` is an
        optional extra, and a technology layer that cannot be used without a
        dispatch optimizer would be the wrong shape.
        """
        from arb import BatterySpec  # noqa: PLC0415

        return BatterySpec(
            power_mw=self.power_w / 1e6,
            energy_mwh=self.energy_wh / 1e6,
            eta_charge=self.eta_charge,
            eta_discharge=self.eta_discharge,
        )

    def describe(self) -> str:
        soc, power = self.evaluated_at
        return (
            f"{self.power_w / 1e6:,.1f} MW / {self.energy_wh / 1e6:,.1f} MWh "
            f"({self.energy_wh / self.power_w:.1f} h)\n"
            f"  eta {self.eta_charge:.3f} charge, {self.eta_discharge:.3f} discharge "
            f"at SoC {soc:.0%} and {power:.0%} power\n"
            f"  round trip {self.round_trip:.3f}; across state of charge "
            f"{self.round_trip_min:.3f}-{self.round_trip_max:.3f} "
            f"(spread {self.spread:.3f})\n"
            f"  across load {self.operable_from:.0%}-100%: spread "
            f"{self.load_spread:.3f}, {self.round_trip_at_rating:.3f} at rating\n"
            f"  self-discharge {100 * self.self_discharge_fraction_per_day:.2f}%/day"
        )


class FuelConverter(Technology):
    """Burns or oxidizes a fuel to make power, and sometimes heat."""

    @property
    @abstractmethod
    def fuel(self) -> str:
        """What it consumes: ``"hydrogen"``, ``"natural_gas"``, ``"biogas"``."""

    @abstractmethod
    def heat_rate_j_per_j(
        self, power_w: np.ndarray, **conditions
    ) -> np.ndarray:
        """Fuel energy per unit of electrical energy, at a load point.

        The reciprocal of efficiency, in the form the power industry states
        it. A function of load because every thermal machine and every fuel
        cell is less efficient at part load, and part load is where a peaker
        lives.
        """

    @abstractmethod
    def envelope(self, **conditions) -> Envelope: ...

    @abstractmethod
    def step(self, command_w: np.ndarray, **conditions) -> StepResult: ...

"""Storage that is not a battery, modelled as the different things it is.

Every storage technology gets quoted as ``power, energy, round-trip
efficiency``. That triple makes them all look like the same object, and the
whole reason to model them separately is that they are not. What actually
distinguishes them is how efficiency and standing loss vary with state — and
measuring that, rather than asserting it, turned up two things worth stating
before the physics.

**The dimension that matters is not the same for every technology.** Sweeping
state of charge at fixed power, and sweeping power at fixed state of charge,
give very different answers depending on which technology is asked, at 50 MW
and each technology's typical duration:

| technology | round trip | spread across SoC | spread across load | standing loss |
|---|---:|---:|---:|---:|
| LFP battery, 4 h | 0.947 | 0.000 | 0.024 | 1.5%/day |
| LTO battery, 0.5 h | 0.922 | 0.000 | 0.069 | 16.8%/day |
| iron-air, 100 h | 0.503 | **0.089** | 0.000 | 0.1%/day |
| flywheel, 0.25 h | 0.807 | 0.000 | 0.079 | **18%/day** |
| gravity, 4 h | 0.777 | 0.000 | 0.063 | 0.0%/day |
| pumped hydro, 8 h | 0.719 | 0.003 | **0.145** | 0.0%/day |
| diabatic CAES, 10 h | 0.598 | **0.077** | 0.060 | 0.0%/day |
| adiabatic CAES, 10 h | 0.517 | **0.066** | 0.052 | 1.0%/day |
| liquid air, 8 h | 0.499 | 0.000 | 0.065 | 0.2%/day |
| molten salt, 10 h | 0.376 | 0.000 | 0.040 | 0.5%/day |

Read across the rows rather than down the first column. **Pumped hydro's
state-of-charge dependence is almost nothing** — about three tenths of a
per cent for a 300-340 m scheme, because high head barely varies as the
reservoir fills — while its *part-load* penalty is the largest here at
fourteen points. **Compressed air is the opposite**: the cavern pressure
effect is real and is the largest state-of-charge dependence of the
mechanical technologies. Iron-air varies with state of charge and not at all
with load. Gravity is the control case and varies with neither except through
its converter.

So a constant round-trip efficiency is defensible for a pumped-hydro scheme
*operated near rating* and indefensible for the same scheme following a
load-following signal, and the reverse holds for a cavern. That is not a
conclusion a single "spread" number could have reached, which is why
:meth:`~plant.tech.base.Store.linearize` reports both.

**And standing loss sorts them more cleanly than efficiency does.** A flywheel
at 0.81 round trip looks competitive with gravity at 0.78 until the 18%
*per day* is included; over a four-hour hold it gives back less than an
iron-air cell at half the efficiency, and over a fifteen-minute frequency
event it beats everything. A model carrying round-trip efficiency but not
standing loss cannot tell a four-hour asset from a hundred-hour one, and will
rank them by the wrong number.

The physics behind each row:

- **Pumped hydro** gains a little efficiency as it fills, because head rises
  and the flow needed for a given power falls, and friction goes as flow
  squared. Its pump and turbine have different peak efficiencies and
  different best-efficiency loads, which is where the part-load penalty comes
  from.
- **Compressed air in a constant-volume cavern** loses efficiency as it
  fills, in both directions: compressing into a higher pressure costs more,
  and expanding from one means throttling away more exergy at the turbine
  inlet. A water-compensated cavern holds pressure constant and avoids both.
- **Liquid air** throws away most of its charge energy in liquefaction and
  then boils off.
- **A flywheel** has an almost flat efficiency curve and loses one to two per
  cent of its energy every hour to windage and bearings.
- **Iron-air** is about 50% round trip and does not care, because it is a
  hundred-hour asset; its state dependence is hydrogen evolution competing
  with iron reduction as the cell approaches full charge.
- **A thermal store** feeding a steam cycle has a discharge "efficiency" that
  is the Rankine efficiency of the power block, around 0.40, and that is not a
  loss in the same sense at all — the energy was never electrical.

**What these models are.** Each is a published functional form with
coefficients in their documented ranges, not a fit to a specific machine. They
are shaped so that a reviewer can reject a coefficient without rejecting the
structure — the same convention as :mod:`plant.hazard.performance`. Where a
real machine's curves are available they should be substituted, and every
coefficient is a constructor argument for that reason. The table above is
reproduced by ``benchmarks/storage_comparison.py``.

References
----------
Luo, X., Wang, J., Dooner, M., Clarke, J. (2015). "Overview of current
development in electrical energy storage technologies and the application
potential in power system operation." *Applied Energy* 137, 511-536.

Barbour, E., Mignard, D., Ding, Y., Li, Y. (2015). "Adiabatic compressed air
energy storage with packed bed thermal energy storage." *Applied Energy* 155,
804-815.

Sandia National Laboratories (2015). *DOE/EPRI Electricity Storage Handbook*.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field

import numpy as np

from plant.tech.base import (
    Capability,
    Envelope,
    StepResult,
    Store,
    TechKind,
    Terminal,
)

__all__ = [
    "RoundTripStore",
    "PumpedHydro",
    "CompressedAir",
    "LiquidAir",
    "Flywheel",
    "GravityStore",
    "IronAir",
    "ThermalStore",
]


@dataclass
class RoundTripStore(Store):
    """Shared state integration for anything that charges and discharges.

    Subclasses supply the physics — :meth:`efficiency_at`,
    :meth:`self_discharge_w` and :meth:`envelope` — and this class walks the
    state forward. The walk is sequential because the state is, and it does
    three things that are easy to get wrong:

    **It respects the state-of-charge bounds by reducing power, not by
    clipping energy.** When a discharge would take the store below its floor,
    the achievable power is backed out from the energy actually available at
    the efficiency that applies. Clipping the energy afterwards would report a
    power the machine never produced and would break the energy balance.

    **It charges standing loss against the store, not against the terminal.**
    Self-discharge does not appear at the terminal; it disappears from the
    reservoir. A model that subtracts it from delivered power reports a
    machine that was running when it was idle.

    **It reports losses by cause.** The gross loss is split by
    :meth:`decompose_loss`, which subclasses override, so the plant waterfall
    carries "penstock friction" and "turbine" separately rather than one
    merged number.

    Sign convention throughout: **positive power is discharge** (export),
    negative is charge.
    """

    label: str
    power_w: float
    energy_wh: float
    soc_min: float = 0.05
    soc_max: float = 0.95
    charge_power_w: float | None = None
    _kind: TechKind = TechKind.MECHANICAL
    _terminal: Terminal = Terminal.AC_GENERATOR
    _capabilities: frozenset[Capability] = field(
        default_factory=lambda: frozenset({Capability.DISPATCHABLE})
    )

    def __post_init__(self) -> None:
        if self.power_w <= 0 or self.energy_wh <= 0:
            raise ValueError("power and energy must be positive")
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ValueError(
                f"state-of-charge window [{self.soc_min}, {self.soc_max}] is empty "
                "or outside [0, 1]"
            )

    # -- Technology identity -------------------------------------------
    @property
    def name(self) -> str:
        return self.label

    @property
    def kind(self) -> TechKind:
        return self._kind

    @property
    def terminal(self) -> Terminal:
        return self._terminal

    @property
    def capabilities(self) -> frozenset[Capability]:
        return self._capabilities

    @property
    def rated_power_w(self) -> float:
        return self.power_w

    @property
    def rated_energy_wh(self) -> float:
        return self.energy_wh

    @property
    def charge_limit_w(self) -> float:
        """Charge power limit. Defaults to the discharge rating.

        Separate because for several of these technologies it is genuinely
        not symmetric: an iron-air cell charges far slower than it
        discharges, and a CAES plant's compressor train is sized
        independently of its expander.
        """
        return self.charge_power_w if self.charge_power_w is not None else self.power_w

    # -- Hooks ----------------------------------------------------------
    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Split the conversion loss by cause. Overridden where it is known."""
        return {f"{self.label}: conversion": gross_loss_w}

    def fuel_ratio(self, power_w: np.ndarray, state_of_charge: np.ndarray) -> np.ndarray:
        """Fuel energy per unit of delivered electrical energy. Zero by default."""
        return np.zeros(np.shape(power_w))

    @abstractmethod
    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray: ...

    @abstractmethod
    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray: ...

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
        )

    # -- The walk --------------------------------------------------------
    def step(
        self,
        command_w: np.ndarray,
        state_of_charge_0: float = 0.5,
        interval_hours: float = 1.0,
        **conditions,
    ) -> StepResult:
        command = np.asarray(command_w, dtype=float)
        n = command.size

        delivered = np.zeros(n)
        soc_series = np.zeros(n)
        gross_loss = np.zeros(n)
        standing = np.zeros(n)

        energy = state_of_charge_0 * self.energy_wh
        floor = self.soc_min * self.energy_wh
        ceiling = self.soc_max * self.energy_wh

        for i in range(n):
            soc = np.array([energy / self.energy_wh])
            limits = self.envelope(soc, **conditions)
            power = float(limits.clip(np.array([command[i]]))[0])
            eta = float(self.efficiency_at(np.array([power]), soc, **conditions)[0])
            eta = min(max(eta, 1e-6), 1.0)

            idle = float(self.self_discharge_w(soc, **conditions)[0]) * interval_hours
            idle = min(idle, max(energy - floor, 0.0))

            if power > 0.0:
                # Discharge: the reservoir gives up more than the terminal sees.
                drawn = power * interval_hours / eta
                available = max(energy - idle - floor, 0.0)
                if drawn > available:
                    drawn = available
                    power = drawn * eta / interval_hours
                energy = energy - drawn - idle
                gross_loss[i] = drawn - power * interval_hours
            elif power < 0.0:
                # Charge: the reservoir receives less than the terminal gives.
                taken = -power * interval_hours
                stored = taken * eta
                room = max(ceiling - (energy - idle), 0.0)
                if stored > room:
                    stored = room
                    taken = stored / eta
                    power = -taken / interval_hours
                energy = energy - idle + stored
                gross_loss[i] = taken - stored
            else:
                energy = energy - idle

            delivered[i] = power
            standing[i] = idle / interval_hours
            soc_series[i] = energy / self.energy_wh

        losses = self.decompose_loss(delivered, soc_series, gross_loss / interval_hours)
        losses[f"{self.label}: standing"] = standing

        ratio = self.fuel_ratio(delivered, soc_series)
        fuel = np.where(delivered > 0.0, delivered * ratio, 0.0)

        return StepResult(
            p_terminal_w=delivered,
            losses_w=losses,
            state={"state_of_charge": soc_series},
            fuel_w=fuel if np.any(fuel) else None,
        )


# ==========================================================================
# Pumped hydro
# ==========================================================================


@dataclass
class PumpedHydro(RoundTripStore):
    """A two-reservoir scheme whose efficiency rises as it fills.

    Head rises with upper-reservoir level, so the flow needed for a given
    power falls, and penstock friction goes as flow squared. The result is
    the opposite of intuition about storage: a pumped-hydro plant is at its
    *best* near full and its worst near empty, and a constant round-trip
    efficiency cannot represent that in either direction.

    Parameters
    ----------
    head_min_m, head_max_m:
        Gross head at empty and at full. The ratio between them is what
        drives the state dependence; a high-head alpine scheme with a small
        upper reservoir barely varies, and a low-head scheme varies a lot.
    turbine_peak, pump_peak:
        Best-point efficiencies. A Francis turbine runs 0.90-0.93 and a pump
        in pumping mode slightly better, which is the source of the
        asymmetry. Quoted separately because the usual single round-trip
        figure hides which half is costing the energy.
    turbine_best_load, pump_best_load:
        Load fraction at best efficiency. A turbine peaks near 0.85 of rated
        flow and falls away sharply below 0.4, which is why a pumped-hydro
        unit is a poor regulation asset in generating mode.
    curvature:
        How sharply efficiency falls away from the best point.
    friction_coefficient:
        Penstock friction as a fraction of head at rated flow. 0.02-0.05 for
        a well-designed waterway.

    Notes
    -----
    Variable-speed machines, which can pump at part load and are the reason
    modern schemes can offer regulation while charging, are not modelled:
    ``pump_best_load`` is fixed. A fixed-speed pump is effectively on or off,
    and representing that properly needs a unit-commitment formulation rather
    than an efficiency curve.
    """

    head_min_m: float = 300.0
    head_max_m: float = 340.0
    turbine_peak: float = 0.91
    pump_peak: float = 0.92
    turbine_best_load: float = 0.85
    pump_best_load: float = 1.0
    curvature: float = 0.35
    friction_coefficient: float = 0.03

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.PUMPED_HYDRO
        self._terminal = Terminal.AC_GENERATOR
        self._capabilities = frozenset(
            {
                Capability.DISPATCHABLE,
                Capability.SYNCHRONOUS,
                Capability.INERTIA,
                Capability.BLACK_START,
            }
        )
        if self.head_min_m <= 0 or self.head_max_m < self.head_min_m:
            raise ValueError("head_max_m must be at least head_min_m, both positive")

    def head_m(self, state_of_charge: np.ndarray) -> np.ndarray:
        """Gross head at a state of charge."""
        soc = np.clip(np.asarray(state_of_charge, dtype=float), 0.0, 1.0)
        return self.head_min_m + (self.head_max_m - self.head_min_m) * soc

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        soc = np.asarray(state_of_charge, dtype=float)
        head_ratio = self.head_m(soc) / self.head_max_m

        discharging = power >= 0.0
        rating = np.where(discharging, self.power_w, self.charge_limit_w)
        load = np.abs(power) / rating

        # Flow for a given power falls as head rises, and friction goes as
        # flow squared. This is the whole state dependence.
        flow = np.divide(load, np.maximum(head_ratio, 1e-6))
        friction = 1.0 - self.friction_coefficient * flow**2

        best = np.where(discharging, self.turbine_best_load, self.pump_best_load)
        peak = np.where(discharging, self.turbine_peak, self.pump_peak)
        machine = peak * (1.0 - self.curvature * (load - best) ** 2)

        return np.clip(machine * friction, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """Evaporation and seepage, which is tiny and not zero.

        A reservoir loses water to evaporation, and at a 1 m/yr net
        evaporation rate on a surface sized for a day of storage that is
        order 0.01%/day of the stored energy. It is carried because
        :meth:`linearize` reports it and because a seasonal scheme's
        evaporation over six months is not nothing.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        return np.full(soc.shape, self.energy_wh * 1e-4 / 24.0)

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        """Generating capability follows head; pumping capability does not.

        A turbine at reduced head cannot reach rated power however far the
        gate opens, which is why a scheme's firm capacity is quoted at
        minimum head. A fixed-speed pump draws roughly constant power
        regardless.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        head_ratio = self.head_m(soc) / self.head_max_m
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w * head_ratio, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
            ramp_up_w_per_s=self.power_w / 60.0,
            ramp_down_w_per_s=self.power_w / 60.0,
            start_time_s=90.0,
            min_stable_w=0.35 * self.power_w,
        )

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Separate waterway friction from machine efficiency.

        Worth separating because they are bought differently: friction is
        bought once with the penstock diameter and machine efficiency is
        bought with the runner.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        head_ratio = self.head_m(soc) / self.head_max_m
        rating = np.where(power_w >= 0.0, self.power_w, self.charge_limit_w)
        load = np.abs(power_w) / rating
        flow = np.divide(load, np.maximum(head_ratio, 1e-6))
        friction_share = np.clip(self.friction_coefficient * flow**2, 0.0, 1.0)
        # Friction's share of the total one-way loss, approximately.
        total_loss_fraction = np.clip(1.0 - self.efficiency_at(power_w, soc), 1e-9, 1.0)
        share = np.clip(friction_share / total_loss_fraction, 0.0, 1.0)
        return {
            f"{self.label}: penstock friction": gross_loss_w * share,
            f"{self.label}: machine": gross_loss_w * (1.0 - share),
        }


# ==========================================================================
# Compressed air
# ==========================================================================


@dataclass
class CompressedAir(RoundTripStore):
    """A cavern whose efficiency *falls* as it fills — the mirror of hydro.

    In a constant-volume cavern the pressure rises as air goes in. Both
    directions get worse:

    - **Charging** compresses into a higher back-pressure, so the compressor
      works against more for every kilogram stored.
    - **Discharging** throttles the air down to a fixed turbine inlet
      pressure, and the exergy between cavern pressure and that set point is
      destroyed. The fuller the cavern, the more is thrown away.

    A water-compensated cavern holds pressure constant and avoids both, at
    the cost of a surface pond — set ``constant_pressure=True`` for that
    arrangement, which is rarer and better and is why the distinction is a
    parameter rather than a footnote.

    Parameters
    ----------
    diabatic:
        ``True`` for the McIntosh and Huntorf arrangement, where the heat of
        compression is thrown away and fuel is burned to reheat the air on
        expansion. The plant then **consumes fuel while discharging**, which
        makes its round-trip efficiency a misleading number on its own: it
        is both a store and a fuel converter, and :meth:`fuel_ratio` is what
        says so. ``False`` is adiabatic, where compression heat goes to a
        thermal store and comes back on expansion — no fuel, lower round
        trip, and a standing loss from the thermal store.
    fuel_ratio_j_per_j:
        Fuel energy per unit of delivered electrical energy, for the
        diabatic case. The McIntosh plant runs near 1.17, against roughly
        2.4 for a simple-cycle gas turbine doing the same job — which is the
        real argument for diabatic CAES and is invisible if the fuel is not
        counted.
    throttle_pressure_fraction:
        Turbine inlet pressure as a fraction of maximum cavern pressure.
        Everything above it is throttled away.
    """

    pressure_min_bar: float = 45.0
    pressure_max_bar: float = 70.0
    compressor_peak: float = 0.84
    expander_peak: float = 0.88
    throttle_pressure_fraction: float = 0.65
    constant_pressure: bool = False
    diabatic: bool = True
    fuel_ratio_j_per_j: float = 1.17
    thermal_store_loss_per_day: float = 0.02

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.COMPRESSED_AIR
        self._terminal = Terminal.AC_GENERATOR
        capabilities = {
            Capability.DISPATCHABLE,
            Capability.SYNCHRONOUS,
            Capability.INERTIA,
        }
        if self.diabatic:
            capabilities.add(Capability.CONSUMES_FUEL)
        self._capabilities = frozenset(capabilities)

    def pressure_bar(self, state_of_charge: np.ndarray) -> np.ndarray:
        if self.constant_pressure:
            return np.full(
                np.shape(state_of_charge), self.pressure_max_bar, dtype=float
            )
        soc = np.clip(np.asarray(state_of_charge, dtype=float), 0.0, 1.0)
        return self.pressure_min_bar + (
            self.pressure_max_bar - self.pressure_min_bar
        ) * soc

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        soc = np.asarray(state_of_charge, dtype=float)
        pressure = self.pressure_bar(soc)
        ratio = pressure / self.pressure_max_bar

        discharging = power >= 0.0
        rating = np.where(discharging, self.power_w, self.charge_limit_w)
        load = np.clip(np.abs(power) / rating, 0.0, 1.5)

        # Compression work rises roughly with the logarithm of pressure
        # ratio; normalized against the maximum so the penalty is zero at
        # the top of the cavern and positive below it.
        compression_penalty = np.log(pressure / self.pressure_min_bar + 1.0) / np.log(
            self.pressure_max_bar / self.pressure_min_bar + 1.0
        )
        charge_eta = self.compressor_peak * (1.0 - 0.12 * compression_penalty)

        # Throttling destroys the exergy between cavern and inlet pressure.
        throttle = np.clip(
            1.0
            - (ratio - self.throttle_pressure_fraction)
            / max(1.0 - self.throttle_pressure_fraction, 1e-6)
            * 0.0,
            0.0,
            1.0,
        )
        del throttle
        over_pressure = np.maximum(ratio - self.throttle_pressure_fraction, 0.0)
        throttle_loss = 0.10 * over_pressure / max(
            1.0 - self.throttle_pressure_fraction, 1e-6
        )
        discharge_eta = self.expander_peak * (1.0 - throttle_loss)

        part_load = 1.0 - 0.10 * (1.0 - load) ** 2
        eta = np.where(discharging, discharge_eta, charge_eta) * part_load

        if not self.diabatic:
            # Adiabatic gives up efficiency on both sides to the thermal
            # store's own round trip, and takes no fuel in exchange.
            eta = eta * 0.93

        return np.clip(eta, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """Cavern leakage is negligible; the thermal store's loss is not.

        A solution-mined salt cavern holds pressure for months. An adiabatic
        plant's packed-bed or molten-salt thermal store does not, and that
        standing loss is the reason adiabatic CAES is a daily-cycle
        technology rather than a weekly one.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        if self.diabatic:
            return np.full(soc.shape, self.energy_wh * 1e-4 / 24.0)
        return soc * self.energy_wh * self.thermal_store_loss_per_day / 24.0

    def fuel_ratio(
        self, power_w: np.ndarray, state_of_charge: np.ndarray
    ) -> np.ndarray:
        if not self.diabatic:
            return np.zeros(np.shape(power_w))
        return np.full(np.shape(power_w), self.fuel_ratio_j_per_j)

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
            ramp_up_w_per_s=self.power_w / 600.0,
            ramp_down_w_per_s=self.power_w / 600.0,
            start_time_s=600.0,
            min_stable_w=0.30 * self.power_w,
        )

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        discharging = power_w >= 0.0
        return {
            f"{self.label}: compression": np.where(discharging, 0.0, gross_loss_w),
            f"{self.label}: expansion and throttling": np.where(
                discharging, gross_loss_w, 0.0
            ),
        }


# ==========================================================================
# Liquid air
# ==========================================================================


@dataclass
class LiquidAir(RoundTripStore):
    """Liquefaction is the loss, and boil-off is the constraint.

    Liquid-air energy storage trades round-trip efficiency for siting
    freedom: no cavern, no mountain, just tanks. The price is that air
    liquefaction is thermodynamically expensive — roughly half the charge
    energy goes into making the liquid, improved by recycling the cold from
    the previous discharge — and that the liquid boils.

    ``cold_recycle`` is the parameter that matters: with no recycle the
    round trip is around 0.25 and the technology is not viable, and with
    good recycle it reaches 0.55-0.60. It is also the parameter that couples
    charge efficiency to *how recently the plant discharged*, which this
    model does not represent — it takes the recycle fraction as a constant,
    which flatters a plant that has been idle.
    """

    liquefaction_specific_eta: float = 0.52
    cold_recycle: float = 0.30
    expander_peak: float = 0.88
    boil_off_per_day: float = 0.004

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.THERMAL_STORE
        self._terminal = Terminal.AC_GENERATOR
        self._capabilities = frozenset(
            {Capability.DISPATCHABLE, Capability.SYNCHRONOUS, Capability.INERTIA}
        )

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        discharging = power >= 0.0
        rating = np.where(discharging, self.power_w, self.charge_limit_w)
        load = np.clip(np.abs(power) / rating, 0.0, 1.5)

        charge_eta = self.liquefaction_specific_eta * (1.0 + 0.45 * self.cold_recycle)
        part_load = 1.0 - 0.08 * (1.0 - load) ** 2
        eta = np.where(discharging, self.expander_peak, charge_eta) * part_load
        return np.clip(eta, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        soc = np.asarray(state_of_charge, dtype=float)
        return soc * self.energy_wh * self.boil_off_per_day / 24.0

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
            ramp_up_w_per_s=self.power_w / 300.0,
            ramp_down_w_per_s=self.power_w / 300.0,
            start_time_s=300.0,
        )

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        discharging = power_w >= 0.0
        return {
            f"{self.label}: liquefaction": np.where(discharging, 0.0, gross_loss_w),
            f"{self.label}: expansion": np.where(discharging, gross_loss_w, 0.0),
        }


# ==========================================================================
# Flywheel
# ==========================================================================


@dataclass
class Flywheel(RoundTripStore):
    """Flat efficiency, brutal standing loss, measured in seconds.

    The technology round-trip efficiency flatters most: 0.85-0.90 one way,
    which looks competitive until the one to two per cent *per hour* of
    windage and bearing loss is included. Over a four-hour hold a flywheel
    gives back less than a 50%-efficient iron-air cell, and over a
    fifteen-minute frequency event it beats everything.

    That is the whole point of carrying standing loss as a first-class term:
    it is what sorts storage technologies by duration, and round-trip
    efficiency is not.
    """

    converter_eta: float = 0.96
    mechanical_eta: float = 0.95
    standing_loss_per_hour: float = 0.015

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.MECHANICAL
        self._terminal = Terminal.AC_LV
        self._capabilities = frozenset(
            {
                Capability.DISPATCHABLE,
                Capability.INVERTER_BASED,
                Capability.FAST_FREQUENCY,
                Capability.INERTIA,
            }
        )

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        rating = np.where(power >= 0.0, self.power_w, self.charge_limit_w)
        load = np.clip(np.abs(power) / rating, 0.0, 1.5)
        # The converter is the only part that cares about load, and it cares
        # the way every power converter does: badly at the bottom.
        converter = self.converter_eta * (1.0 - 0.06 * (1.0 - load) ** 2)
        return np.clip(converter * self.mechanical_eta, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        soc = np.asarray(state_of_charge, dtype=float)
        return soc * self.energy_wh * self.standing_loss_per_hour

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
        )


# ==========================================================================
# Gravity
# ==========================================================================


@dataclass
class GravityStore(RoundTripStore):
    """Mass lifted against gravity. Simple, and genuinely nearly constant.

    Included partly because it is real and partly as the **control case**: a
    gravity store's efficiency really is close to constant, because the
    potential energy per unit mass does not depend on how many units are
    already up, and a raised mass stays raised. So its
    :meth:`~plant.tech.base.Store.linearize` spread comes out small — and
    that contrast is what shows the spread is measuring something real for
    pumped hydro and compressed air rather than being an artifact of the
    method. A model in which every technology looked state-dependent would
    be suspicious; this one does not.

    The loss is in the drivetrain and the converter, and it is symmetric.
    """

    drivetrain_eta: float = 0.93
    converter_eta: float = 0.96

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.MECHANICAL
        self._terminal = Terminal.AC_LV
        self._capabilities = frozenset(
            {Capability.DISPATCHABLE, Capability.INVERTER_BASED}
        )

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        rating = np.where(power >= 0.0, self.power_w, self.charge_limit_w)
        load = np.clip(np.abs(power) / rating, 0.0, 1.5)
        converter = self.converter_eta * (1.0 - 0.05 * (1.0 - load) ** 2)
        return np.clip(converter * self.drivetrain_eta, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """Zero, and meant literally."""
        return np.zeros(np.shape(state_of_charge))

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
            ramp_up_w_per_s=self.power_w / 10.0,
            ramp_down_w_per_s=self.power_w / 10.0,
        )


# ==========================================================================
# Iron-air
# ==========================================================================


@dataclass
class IronAir(RoundTripStore):
    """A hundred-hour store that is half efficient and does not care.

    Iron-air cells rust and un-rust. The round trip is around 0.50, which
    disqualifies the technology from everything a lithium pack does and
    qualifies it for the thing lithium cannot do at any price: multi-day
    duration at a materials cost of iron and air.

    Two asymmetries matter and both are represented. **Charging is slower
    than discharging** — the reduction reaction is the rate-limiting one —
    so ``charge_power_w`` is typically a fraction of the discharge rating.
    And **efficiency falls as the cell approaches full charge**, because
    hydrogen evolution starts competing with iron reduction, which is a real
    parasitic current and not a fitting artifact.
    """

    discharge_eta: float = 0.74
    charge_eta_base: float = 0.68
    hydrogen_evolution_onset: float = 0.75
    hydrogen_evolution_penalty: float = 0.22
    self_discharge_per_day: float = 0.002

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.METAL_AIR
        self._terminal = Terminal.AC_LV
        self._capabilities = frozenset(
            {Capability.DISPATCHABLE, Capability.INVERTER_BASED}
        )
        if self.charge_power_w is None:
            # The reduction reaction is the slow one: a hundred-hour cell
            # typically charges at a third of its discharge rate.
            self.charge_power_w = self.power_w / 3.0

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        soc = np.asarray(state_of_charge, dtype=float)
        discharging = power >= 0.0

        over = np.maximum(soc - self.hydrogen_evolution_onset, 0.0) / max(
            1.0 - self.hydrogen_evolution_onset, 1e-6
        )
        charge = self.charge_eta_base * (1.0 - self.hydrogen_evolution_penalty * over)
        return np.clip(np.where(discharging, self.discharge_eta, charge), 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        soc = np.asarray(state_of_charge, dtype=float)
        return soc * self.energy_wh * self.self_discharge_per_day / 24.0

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        soc = np.asarray(state_of_charge, dtype=float)
        charging = power_w < 0.0
        over = np.maximum(soc - self.hydrogen_evolution_onset, 0.0) / max(
            1.0 - self.hydrogen_evolution_onset, 1e-6
        )
        parasitic_share = np.where(charging, np.clip(over * 0.5, 0.0, 1.0), 0.0)
        return {
            f"{self.label}: hydrogen evolution": gross_loss_w * parasitic_share,
            f"{self.label}: electrochemical": gross_loss_w * (1.0 - parasitic_share),
        }


# ==========================================================================
# Thermal store
# ==========================================================================


@dataclass
class ThermalStore(RoundTripStore):
    """Heat in, heat out, and a power block in between.

    The two-tank molten-salt store a solar-thermal plant uses. Its
    "efficiency" is not comparable with a battery's and the model says so:
    charging is a heat transfer at better than 0.98, and discharging is the
    Rankine efficiency of the steam cycle, around 0.40. Multiplying them
    gives a round trip near 0.39, which is a true number and a meaningless
    comparison, because the energy going in was never electrical.

    Carried here anyway, because a solar-thermal plant with storage is a
    store from the grid's point of view and the interconnection and
    economics layers need it to behave like one. What they must not do is
    put that 0.39 next to a battery's 0.86 in a table, which is why
    :attr:`heat_based` exists as a flag for a report to check.
    """

    charge_eta: float = 0.985
    power_block_eta: float = 0.40
    standing_loss_per_day: float = 0.01
    heat_based: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.THERMAL_STORE
        self._terminal = Terminal.AC_GENERATOR
        self._capabilities = frozenset(
            {
                Capability.DISPATCHABLE,
                Capability.SYNCHRONOUS,
                Capability.INERTIA,
            }
        )

    def efficiency_at(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        power = np.asarray(power_w, dtype=float)
        rating = np.where(power >= 0.0, self.power_w, self.charge_limit_w)
        load = np.clip(np.abs(power) / rating, 0.0, 1.5)
        # A steam turbine at part load is markedly worse; a heat exchanger
        # barely notices.
        block = self.power_block_eta * (1.0 - 0.18 * (1.0 - load) ** 2)
        return np.clip(np.where(power >= 0.0, block, self.charge_eta), 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        soc = np.asarray(state_of_charge, dtype=float)
        return soc * self.energy_wh * self.standing_loss_per_day / 24.0

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
            ramp_up_w_per_s=self.power_w / 1800.0,
            ramp_down_w_per_s=self.power_w / 1800.0,
            start_time_s=3600.0,
            min_stable_w=0.25 * self.power_w,
        )

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        discharging = power_w >= 0.0
        return {
            f"{self.label}: heat exchange": np.where(discharging, 0.0, gross_loss_w),
            f"{self.label}: power block": np.where(discharging, gross_loss_w, 0.0),
        }

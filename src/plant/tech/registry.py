"""Every technology the model can hold, with the numbers that sort them.

A registry rather than a catalogue: it maps a name to a factory and to the
handful of facts a screening study needs before it builds anything — duration
class, whether the resource is inverter-based, whether it burns fuel, whether
it turns a synchronous machine.

That last group is why this exists. The interconnection work asks questions
that are not about megawatt-hours: a short-circuit screen needs to know
whether to use a current-limited contribution or a sub-transient reactance, a
weak-grid study needs to know who provides inertia, and a capacity accreditation
needs to know the duration. Having to instantiate a 100 MW compressed-air plant
to find out whether it is synchronous is the wrong shape.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from plant.tech.base import Capability, TechKind, Technology
from plant.tech.bess import BatteryStore
from plant.tech.storage import (
    CompressedAir,
    Flywheel,
    GravityStore,
    IronAir,
    LiquidAir,
    PumpedHydro,
    ThermalStore,
)

__all__ = ["TechSpec", "REGISTRY", "build", "list_technologies", "by_capability"]


@dataclass(frozen=True)
class TechSpec:
    """What a screening study needs before committing to a technology.

    Parameters
    ----------
    typical_duration_h:
        The duration the technology is actually built at, which is a
        stronger classifier than its efficiency. A flywheel at four hours
        and an iron-air cell at fifteen minutes are both technically
        possible and neither is ever built.
    typical_round_trip:
        For orientation only. The whole argument of
        :mod:`plant.tech.storage` is that this is a function and not a
        number; it is here so a reader can see at a glance which
        technologies trade efficiency for duration.
    """

    factory: Callable[..., Technology]
    kind: TechKind
    typical_duration_h: float
    typical_round_trip: float
    capabilities: frozenset[Capability]
    note: str


def _spec(factory, kind, duration, round_trip, capabilities, note) -> TechSpec:
    return TechSpec(factory, kind, duration, round_trip, frozenset(capabilities), note)


_INVERTER = {Capability.DISPATCHABLE, Capability.INVERTER_BASED}
_SYNC = {Capability.DISPATCHABLE, Capability.SYNCHRONOUS, Capability.INERTIA}

REGISTRY: dict[str, TechSpec] = {
    "bess_lfp": _spec(
        lambda **kw: BatteryStore(chemistry="LFP", **kw),
        TechKind.ELECTROCHEMICAL, 4.0, 0.91,
        _INVERTER | {Capability.FAST_FREQUENCY, Capability.GRID_FORMING},
        "the default grid battery since about 2021; flat efficiency across the "
        "whole state-of-charge window, which no other technology here manages",
    ),
    "bess_nmc": _spec(
        lambda **kw: BatteryStore(chemistry="NMC", **kw),
        TechKind.ELECTROCHEMICAL, 2.0, 0.92,
        _INVERTER | {Capability.FAST_FREQUENCY, Capability.GRID_FORMING},
        "higher energy density and a lower thermal runaway onset; common where "
        "footprint binds",
    ),
    "bess_lto": _spec(
        lambda **kw: BatteryStore(chemistry="LTO", **kw),
        TechKind.ELECTROCHEMICAL, 0.5, 0.93,
        _INVERTER | {Capability.FAST_FREQUENCY, Capability.GRID_FORMING},
        "very high rate capability and cycle life, poor energy density; "
        "frequency regulation duty",
    ),
    "iron_air": _spec(
        IronAir, TechKind.METAL_AIR, 100.0, 0.50, _INVERTER,
        "multi-day duration at the materials cost of iron and air; charges at "
        "roughly a third of its discharge rate and loses efficiency near full "
        "charge to hydrogen evolution",
    ),
    "flywheel": _spec(
        Flywheel, TechKind.MECHANICAL, 0.25, 0.88,
        _INVERTER | {Capability.FAST_FREQUENCY, Capability.INERTIA},
        "one to two per cent of stored energy lost every hour, which is why "
        "round-trip efficiency flatters it and duration damns it",
    ),
    "gravity": _spec(
        GravityStore, TechKind.MECHANICAL, 4.0, 0.80, _INVERTER,
        "the control case: efficiency genuinely is nearly constant, and a "
        "raised mass stays raised",
    ),
    "pumped_hydro": _spec(
        PumpedHydro, TechKind.PUMPED_HYDRO, 8.0, 0.80,
        _SYNC | {Capability.BLACK_START},
        "efficiency rises as it fills, because head rises and friction goes as "
        "flow squared; still most of the world's installed storage",
    ),
    "caes_diabatic": _spec(
        lambda **kw: CompressedAir(diabatic=True, **kw),
        TechKind.COMPRESSED_AIR, 10.0, 0.54,
        _SYNC | {Capability.CONSUMES_FUEL},
        "burns fuel on expansion, so its round-trip efficiency is not "
        "comparable with anything else here; the honest comparison is against "
        "a simple-cycle turbine, where it wins",
    ),
    "caes_adiabatic": _spec(
        lambda **kw: CompressedAir(diabatic=False, **kw),
        TechKind.COMPRESSED_AIR, 10.0, 0.65, _SYNC,
        "stores the compression heat instead of burning fuel; the thermal "
        "store's standing loss makes it a daily-cycle technology",
    ),
    "liquid_air": _spec(
        LiquidAir, TechKind.THERMAL_STORE, 8.0, 0.55, _SYNC,
        "no cavern and no mountain, at the cost of liquefaction losses and "
        "boil-off",
    ),
    "thermal_store": _spec(
        ThermalStore, TechKind.THERMAL_STORE, 10.0, 0.39, _SYNC,
        "two-tank molten salt behind a steam cycle; its round trip includes "
        "the Rankine efficiency and is therefore not a storage efficiency at all",
    ),
}


def build(name: str, **kwargs) -> Technology:
    """Instantiate a registered technology.

    Raises with the list rather than a bare ``KeyError``, the same
    convention as the SKU resolver: a caller who misremembered a name
    should be told what the names are.
    """
    if name not in REGISTRY:
        raise KeyError(
            f"no technology named {name!r}. Registered: {sorted(REGISTRY)}"
        )
    return REGISTRY[name].factory(**kwargs)


def list_technologies(kind: TechKind | None = None) -> tuple[str, ...]:
    return tuple(
        sorted(n for n, s in REGISTRY.items() if kind is None or s.kind is kind)
    )


def by_capability(capability: Capability) -> tuple[str, ...]:
    """Everything that can do something.

    The query the interconnection screens actually make: which of these
    contribute inertia, which are current-limited in a fault, which can
    black start.
    """
    return tuple(
        sorted(n for n, s in REGISTRY.items() if capability in s.capabilities)
    )

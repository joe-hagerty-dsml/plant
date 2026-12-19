"""The technology layer: anything the plant model can hold.

Phases 0 to 3 modelled a PV plant. Everything below the inverter's AC
terminals never knew it was PV, and this layer makes that explicit so the
same electrical, interconnection and economic machinery holds a battery, a
pumped-hydro scheme, a compressed-air cavern, a liquid-air plant, an
iron-air cell, a flywheel, a gravity store, a molten-salt thermal store — and
the hydrogen and solar-thermal technologies that are next.

- :mod:`plant.tech.base` — what every technology has to be able to say:
  :class:`~plant.tech.base.Generator`,
  :class:`~plant.tech.base.Store`,
  :class:`~plant.tech.base.FuelConverter`.
- :mod:`plant.tech.storage` — the non-electrochemical stores, each with the
  state-dependent physics that actually distinguishes it.
- :mod:`plant.tech.bess` — batteries, as an adapter onto ``pack`` and ``arb``
  rather than a third implementation of cell physics.
- :mod:`plant.tech.registry` — name to factory, plus the facts a screening
  study needs before it builds anything.

**The claim this layer is built around.** Storage is universally quoted as
``power, energy, round-trip efficiency``, and that triple makes every
technology look like the same object. It is not. Pumped hydro gets *more*
efficient as it fills; compressed air in a constant-volume cavern gets
*less*, in both directions. A flywheel's efficiency is flat and it loses one
to two per cent of its energy every hour. Iron-air is 50% efficient and that
is irrelevant to what it is for. A thermal store's "round trip" includes a
Rankine efficiency and is not a storage number at all.

:meth:`~plant.tech.base.Store.linearize` produces the constant-efficiency
triple that ``arb.dispatch`` needs and **reports the spread it is hiding**, so
a dispatch built on the constant can be checked rather than trusted.
"""

from __future__ import annotations

from plant.tech.base import (
    Capability,
    Envelope,
    FuelConverter,
    Generator,
    LinearizedStore,
    StepResult,
    Store,
    TechKind,
    Technology,
    Terminal,
)
from plant.tech.bess import CHEMISTRY_DEFAULTS, BatteryStore
from plant.tech.registry import REGISTRY, TechSpec, build, by_capability, list_technologies
from plant.tech.storage import (
    CompressedAir,
    Flywheel,
    GravityStore,
    IronAir,
    LiquidAir,
    PumpedHydro,
    RoundTripStore,
    ThermalStore,
)

__all__ = [
    "CHEMISTRY_DEFAULTS",
    "REGISTRY",
    "BatteryStore",
    "Capability",
    "CompressedAir",
    "Envelope",
    "Flywheel",
    "FuelConverter",
    "Generator",
    "GravityStore",
    "IronAir",
    "LinearizedStore",
    "LiquidAir",
    "PumpedHydro",
    "RoundTripStore",
    "StepResult",
    "Store",
    "TechKind",
    "TechSpec",
    "Technology",
    "Terminal",
    "ThermalStore",
    "build",
    "by_capability",
    "list_technologies",
]

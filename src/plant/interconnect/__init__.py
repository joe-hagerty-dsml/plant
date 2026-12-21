"""Interconnection: the screens, the equipment they imply, and the economics.

Phase 5 of ``docs/ROADMAP.md``, expanded well beyond "screens" because the
package's claim is about equipment rather than paperwork. Three pieces:

- :mod:`plant.interconnect.fault` — what the plant contributes to a fault,
  which depends on what the plant *is*. A synchronous machine of a given
  rating contributes four to seven times its rated current; an inverter-based
  resource contributes 1.1 to 1.5 and then stops, because the converter's
  current controller refuses to exceed its limit. Those differ by a factor of
  three to four and almost everything a utility cares about turns on them.
- :mod:`plant.interconnect.screens` — the fast-track and Rule 21 screens,
  each reported with its **margin**, because "fails the penetration screen by
  3%" is a project you fix by building 97% as much and "fails by 60%" is a
  project at the wrong location.
- :mod:`plant.interconnect.coordination` — what the plant does to protection
  that was already there and already worked. The screens ask whether the
  plant's contribution exceeds a fraction of the circuit's duty; a plant can
  pass that comfortably and still break the feeder, because the utility's
  relay measures only its own share of a downstream fault while the fault
  itself gets larger. A 1 MW plant on a 12.47 kV feeder passes all eight
  screens with its fault contribution at 8% of the threshold, and still
  converts a momentary outage into a truck roll by defeating a fuse-saving
  scheme.
- :mod:`plant.interconnect.equipment` — what the requirements make you buy,
  across direct, distribution and transmission connection, with **what
  required each item** recorded on it so a reviewer can argue with the
  requirement rather than with a total.

**Failed screens buy equipment, and that is the mechanism.** A failed
grounding screen buys a grounding transformer. A failed voltage-rise screen
buys regulation, and absorbing vars to fix it costs energy every hour the
plant runs — which shows up in :mod:`plant.electrical` as extra ``I²R``. A
failed system-strength screen buys a synchronous condenser. Those are the
"true implications" of an interconnection requirement, and they are usually
larger than the study fee that gets all the attention.

**Lead time is reported separately from cost**, because for the
high-voltage items it is the binding constraint: a 245 kV breaker at 78 weeks
and a 100 MVA step-up at 120 weeks decide a schedule in a way their prices do
not, and missing an in-service date usually means losing a queue position.
"""

from __future__ import annotations

from plant.interconnect.coordination import (
    DESENSITIZATION_LIMIT_FRACTION,
    DESENSITIZATION_LIMIT_S,
    CoordinationStudy,
    InfeedEffect,
    coordination_study,
    infeed_effect,
    screen_desensitization,
    screen_fuse_saving,
    screen_sympathetic_tripping,
)
from plant.interconnect.equipment import (
    BREAKERS_PER_POSITION,
    BillOfMaterials,
    BusConfiguration,
    InterconnectionPath,
    Requirement,
    requirements,
    resolve_bill,
)
from plant.interconnect.fault import (
    FaultContribution,
    PointOfInterconnection,
    available_fault_current_ka,
    contribution,
    short_circuit_ratio,
)
from plant.interconnect.screens import (
    IEEE1547Category,
    Jurisdiction,
    ScreenResult,
    ride_through_category,
    run_screens,
    screen_fault_contribution,
    screen_network_secondary,
    screen_penetration,
    screen_stiffness,
    screen_system_strength,
    screen_transformer_configuration,
    screen_voltage_fluctuation,
    screen_voltage_rise,
)

__all__ = [
    "CoordinationStudy",
    "DESENSITIZATION_LIMIT_FRACTION",
    "DESENSITIZATION_LIMIT_S",
    "InfeedEffect",
    "coordination_study",
    "infeed_effect",
    "screen_desensitization",
    "screen_fuse_saving",
    "screen_sympathetic_tripping",
    "BREAKERS_PER_POSITION",
    "BillOfMaterials",
    "BusConfiguration",
    "FaultContribution",
    "IEEE1547Category",
    "InterconnectionPath",
    "Jurisdiction",
    "PointOfInterconnection",
    "Requirement",
    "ScreenResult",
    "available_fault_current_ka",
    "contribution",
    "requirements",
    "resolve_bill",
    "ride_through_category",
    "run_screens",
    "screen_fault_contribution",
    "screen_network_secondary",
    "screen_penetration",
    "screen_stiffness",
    "screen_system_strength",
    "screen_transformer_configuration",
    "screen_voltage_fluctuation",
    "screen_voltage_rise",
    "short_circuit_ratio",
]

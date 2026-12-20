"""The equipment database: parts with provenance, and a resolver over them.

This is the layer that makes every loss, every clearing time and every dollar
in the package come from a part rather than from a percentage.

- :mod:`plant.sku.records` - what a part is, what it costs, and when its
  numbers expire.
- :mod:`plant.sku.cec` - ingestion of the CEC module and inverter lists.
- :mod:`plant.sku.passive` - transformers and conductor, from the standards.
- :mod:`plant.sku.switching` - breakers, reclosers, fuses, relays and
  instrument transformers: the classes the interconnection work runs on.
- :mod:`plant.sku.protection` - time-current curves and whether two devices
  coordinate.
- :mod:`plant.sku.machinery` - trackers, rotating machinery and
  electrochemical stacks.
- :mod:`plant.sku.resolve` - a design intent to an actual part.

**Protection is where "from parts" becomes something stronger.** A relay is
not a number, it is a *curve*, and whether a plant coordinates is a property
of the curves of every device in series — which is a question no amount of
nameplate data answers. A utility reviewing an interconnection asks whether
the switchgear can interrupt the fault the plant now contributes, whether the
protection coordinates, whether the relay even has the elements being asked
for, and whether the metering is to settlement standard. All four are
answered here.

**Cost is treated like the decaying data it is.** Equipment parameters are
stable — a transformer's impedance is the number it was in 2015 — and prices
are not: large-transformer lead times roughly tripled between 2021 and 2024
while prices rose by more than half. So a :class:`~plant.sku.records.Cost`
carries its own year, source, scope and lead time, and
:meth:`~plant.sku.records.Cost.escalate` refuses to move across years without
being handed the index to use. Lead time sits next to the price because for
high-voltage breakers and large transformers it is the lead time, not the
price, that decides a schedule.

    >>> from datetime import date
    >>> from plant.sku import SKUClass, Near, default_catalog
    >>> catalog = default_catalog()
    >>> xfmr = catalog.resolve(SKUClass.TRANSFORMER, primary_kv=34.5,
    ...                        prefer=Near("kva", 2500))
    >>> xfmr.key
    'pad-2500-34.5-0.6'
    >>> round(xfmr.x_over_r, 2)
    9.34
    >>> round(xfmr.no_load_mwh_per_year(), 1)
    18.0
"""

from __future__ import annotations

from plant.sku.benchmarks import (
    ATB_YEAR,
    BENCHMARKS,
    CostBasis,
    TechnologyCost,
    benchmark,
    estimate_capex,
    total_plant_capex,
)
from plant.sku.cache import CACHE_DIR, LibraryCache
from plant.sku.cec import (
    CEC_INVERTERS_URL,
    CEC_MODULES_URL,
    Library,
    load_inverters,
    load_modules,
    parse_inverters,
    parse_modules,
)
from plant.sku.libraries import (
    SAM_LIBRARIES,
    load_sam_libraries,
    load_srcc_collectors,
    load_trough_collectors,
    load_trough_receivers,
    load_wind_turbines,
)
from plant.sku.machinery import MACHINES, STACKS, TRACKERS
from plant.sku.passive import CONDUCTORS, TRANSFORMERS
from plant.sku.protection import (
    CURVE_CONSTANTS,
    CoordinationResult,
    CurveShape,
    CurveStandard,
    DefiniteTime,
    FuseCurve,
    TimeCurrentCurve,
    coordination,
)
from plant.sku.records import (
    CONFIDENCE_SPREAD,
    DEFAULT_STALENESS,
    SKU,
    BreakerSKU,
    ConductorSKU,
    Confidence,
    CostBand,
    ElectrochemicalStackSKU,
    FuseSKU,
    InstrumentTransformerSKU,
    InverterSKU,
    ModuleSKU,
    Provenance,
    RecloserSKU,
    RelaySKU,
    RotatingMachineSKU,
    SKUClass,
    SolarCollectorSKU,
    Staleness,
    StalenessPolicy,
    TrackerSKU,
    TransformerSKU,
    TroughCollectorSKU,
    TroughReceiverSKU,
    WindTurbineSKU,
)
from plant.sku.resolve import (
    AtLeast,
    AtMost,
    Between,
    Catalog,
    Constraint,
    Contains,
    Exactly,
    Max,
    Min,
    Near,
    NoMatch,
    Objective,
    OneOf,
    default_catalog,
)
from plant.sku.switching import (
    BREAKERS,
    FUSES,
    INSTRUMENT_TRANSFORMERS,
    RECLOSERS,
    RELAYS,
)

__all__ = [
    "ATB_YEAR",
    "BENCHMARKS",
    "CostBasis",
    "TechnologyCost",
    "benchmark",
    "estimate_capex",
    "total_plant_capex",
    "BREAKERS",
    "CACHE_DIR",
    "CURVE_CONSTANTS",
    "CEC_INVERTERS_URL",
    "CEC_MODULES_URL",
    "CONDUCTORS",
    "DEFAULT_STALENESS",
    "FUSES",
    "INSTRUMENT_TRANSFORMERS",
    "MACHINES",
    "RECLOSERS",
    "RELAYS",
    "SAM_LIBRARIES",
    "SKU",
    "STACKS",
    "TRACKERS",
    "TRANSFORMERS",
    "AtLeast",
    "AtMost",
    "Between",
    "BreakerSKU",
    "Catalog",
    "ConductorSKU",
    "Constraint",
    "Contains",
    "CONFIDENCE_SPREAD",
    "Confidence",
    "CoordinationResult",
    "CostBand",
    "CurveShape",
    "CurveStandard",
    "DefiniteTime",
    "ElectrochemicalStackSKU",
    "Exactly",
    "FuseCurve",
    "FuseSKU",
    "InstrumentTransformerSKU",
    "InverterSKU",
    "Library",
    "LibraryCache",
    "Max",
    "Min",
    "ModuleSKU",
    "Near",
    "NoMatch",
    "Objective",
    "OneOf",
    "Provenance",
    "RecloserSKU",
    "RelaySKU",
    "RotatingMachineSKU",
    "SKUClass",
    "SolarCollectorSKU",
    "Staleness",
    "StalenessPolicy",
    "TimeCurrentCurve",
    "TrackerSKU",
    "TransformerSKU",
    "TroughCollectorSKU",
    "TroughReceiverSKU",
    "WindTurbineSKU",
    "coordination",
    "default_catalog",
    "load_inverters",
    "load_modules",
    "load_sam_libraries",
    "load_srcc_collectors",
    "load_trough_collectors",
    "load_trough_receivers",
    "load_wind_turbines",
    "parse_inverters",
    "parse_modules",
]

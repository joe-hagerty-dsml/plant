"""The equipment database: parts with provenance, and a resolver over them.

This is the layer that makes every loss and every dollar in the package come
from a part rather than from a percentage. Four pieces:

- :mod:`plant.sku.records` - what a part is, and when its numbers expire.
- :mod:`plant.sku.cec` - ingestion of the CEC module and inverter lists.
- :mod:`plant.sku.passive` - transformers and conductor, from the standards.
- :mod:`plant.sku.resolve` - a design intent to an actual part.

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
from plant.sku.passive import CONDUCTORS, TRANSFORMERS
from plant.sku.records import (
    DEFAULT_STALENESS,
    SKU,
    ConductorSKU,
    InverterSKU,
    ModuleSKU,
    Provenance,
    SKUClass,
    Staleness,
    StalenessPolicy,
    TransformerSKU,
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

__all__ = [
    "CACHE_DIR",
    "CEC_INVERTERS_URL",
    "CEC_MODULES_URL",
    "CONDUCTORS",
    "DEFAULT_STALENESS",
    "SKU",
    "TRANSFORMERS",
    "AtLeast",
    "AtMost",
    "Between",
    "Catalog",
    "ConductorSKU",
    "Constraint",
    "Contains",
    "Exactly",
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
    "SKUClass",
    "Staleness",
    "StalenessPolicy",
    "TransformerSKU",
    "default_catalog",
    "load_inverters",
    "load_modules",
    "parse_inverters",
    "parse_modules",
]

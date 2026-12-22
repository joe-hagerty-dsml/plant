"""The ``hzrd`` bridge: forcing, exposure, and hazard-driven performance.

Phase 3 of ``docs/ROADMAP.md``, and the integration the plan called the
richest in the suite. Four pieces:

- :mod:`plant.hazard.perils` — the hazard families, the column each index
  arrives in, and which of them are normalized rather than physical.
- :mod:`plant.hazard.exposure` — which perils reach which plant asset, and
  through which channel: performance or survival.
- :mod:`plant.hazard.forcing` — the contract. Daily rows for one site, read
  from an ``hzrd`` gold export, with no physics in the reader.
- :mod:`plant.hazard.performance` — hazard to performance: soiling, snow
  cover, tracker stow, inverter ambient derate, conductor temperature.

**The bridge is a contract, not an import.** ``hzrd`` is a Spark and Delta
platform. Its hazard kernels are pure numpy, but they reach a foundation layer
that is not, so importing them would make ``pyspark`` a dependency of a
soiling calculation. What crosses the boundary instead is data in a documented
shape, and the column names in :mod:`plant.hazard.perils` are transcribed from
``hzrd``'s own schemas so that the documentation is checkable.

**The performance channel is the one that is usually an input rather than a
model.** Soiling is conventionally a monthly percentage someone types in.
Here it is a consequence of the weather — accumulating through a dry spring
at a stated rate and cleared by a 6 mm rain event — alongside a snowfall that
takes a string to zero until the glass warms, and a gust above the stow
threshold that is a countable, dated loss of generation. Those arrive here as per-interval
derates, and :func:`plant.electrical.simulate.simulate` reports each as its
own line in the waterfall rather than folding them into one number.

The survival channel — fragility curves per equipment class, and the
consequence model that prices them — is :mod:`plant.hazard.fragility`.
"""

from __future__ import annotations

from plant.hazard.exposure import (
    EXPOSURE,
    AssetClass,
    Channel,
    Exposure,
    assets_for,
    perils_for,
)
from plant.hazard.forcing import HazardForcing, read_gold_csv
from plant.hazard.fragility import (
    FRAGILITY_PRIORS,
    Consequence,
    Fragility,
    consequence,
    to_rsk_records,
)
from plant.hazard.performance import (
    Derates,
    conductor_temperature,
    from_forcing,
    inverter_ambient_derate,
    snow_cover,
    soiling,
    stow_derate,
    stow_mask,
)
from plant.hazard.perils import MET_COLUMNS, PERILS, Peril, peril_for_column

__all__ = [
    "EXPOSURE",
    "MET_COLUMNS",
    "PERILS",
    "FRAGILITY_PRIORS",
    "AssetClass",
    "Channel",
    "Consequence",
    "Derates",
    "Exposure",
    "Fragility",
    "HazardForcing",
    "Peril",
    "assets_for",
    "conductor_temperature",
    "consequence",
    "from_forcing",
    "inverter_ambient_derate",
    "peril_for_column",
    "perils_for",
    "read_gold_csv",
    "snow_cover",
    "soiling",
    "stow_derate",
    "stow_mask",
    "to_rsk_records",
]

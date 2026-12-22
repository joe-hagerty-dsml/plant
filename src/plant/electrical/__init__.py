"""The plant electrical network: DC strings to the point of interconnection.

Phase 2 of ``docs/ROADMAP.md``, and the thing the package's claim rests on.
A collection system is conventionally given as a derate; this gives it as a
list of causes that adds up.

- :mod:`plant.electrical.topology` — what a plant is made of.
- :mod:`plant.electrical.sizing` — the string checks a DC/AC ratio cannot
  express, each reported with its margin.
- :mod:`plant.electrical.dc` — the array solved as one circuit, so that
  wiring resistance moves the operating point instead of being subtracted
  from it afterwards.
- :mod:`plant.electrical.network` — backward-forward power flow on the
  radial collection circuit, with voltage rise rather than drop.
- :mod:`plant.electrical.losses` — the waterfall, which closes exactly.
- :mod:`plant.electrical.simulate` — the assembly.
- :mod:`plant.electrical.reference` — a plausible plant, so that the
  documented numbers have a subject that is code rather than prose.

The validation gate is in ``benchmarks/collection_loss.py``: total modelled
collection loss must land in the 2-4% range the literature reports for a
utility-scale plant. If it does not, the network is wrong, not the benchmark.
"""

from __future__ import annotations

from plant.electrical.dc import BlockDC, block_params, solve_block
from plant.electrical.losses import LOSS_LABELS, LossWaterfall
from plant.electrical.network import FeederFlow, SegmentFlow, solve_feeder
from plant.electrical.reference import reference_plant
from plant.electrical.simulate import PlantResult, Weather, simulate
from plant.electrical.sizing import Check, SizingReport, check_block
from plant.electrical.topology import (
    ArrayBlock,
    Feeder,
    FeederNode,
    FeederSegment,
    PadMount,
    PlantDesign,
    StringDesign,
    Substation,
)

__all__ = [
    "LOSS_LABELS",
    "ArrayBlock",
    "BlockDC",
    "Check",
    "Feeder",
    "FeederFlow",
    "FeederNode",
    "FeederSegment",
    "LossWaterfall",
    "PadMount",
    "PlantDesign",
    "PlantResult",
    "SegmentFlow",
    "SizingReport",
    "StringDesign",
    "Substation",
    "Weather",
    "block_params",
    "check_block",
    "reference_plant",
    "simulate",
    "solve_block",
    "solve_feeder",
]

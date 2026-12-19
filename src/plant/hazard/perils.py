"""The perils, and the column each one arrives in.

``hzrd`` publishes one gold table per hazard family, keyed by H3 cell and
date, each carrying a normalized hazard index alongside the physical
intermediates it was computed from. This module is the list of those families
as ``plant`` consumes them: the peril, the column its index lands in, and —
more usefully — what the index actually measures and therefore what it is
allowed to be used for.

**The bridge is a contract, not an import.** ``hzrd`` is a Spark and Delta
platform; its hazard kernels are pure numpy but they reach a foundation layer
that is not, so importing them drags in ``pyspark``. Making ``plant`` depend
on that to compute a soiling derate would be absurd. So what crosses the
boundary is *data in a documented shape* — see :mod:`plant.hazard.forcing` —
and the column names below are that documentation. They are transcribed from
``hzrd``'s own schemas rather than invented, and
``tests/test_hazard.py::test_the_peril_columns_match_hzrds_schemas`` is the
check that they have not drifted, when a checkout is available.

**Two of these are support models rather than hazards.** ``snow_shedding``
publishes a *probability* in a forecast window, not an index against a
climatology, because its job is to feed the snow model rather than to stand
on its own. ``line_slap_support`` publishes no index at all and so has no
entry here. Discovering that is what the schema check in
``tests/test_hazard.py`` is for: the first version of this table gave
``snow_shedding`` an index column that does not exist.

**A normalized index is not a physical quantity.** Most of these columns are
mapped to roughly [0, 1] against a climatology, which makes them comparable
across sites and useless as an input to physics. A soiling model needs
millimetres of rain, not a drought index; a stow model needs metres per
second, not a wind index. :class:`Peril` therefore records whether the index
is normalized, and :mod:`plant.hazard.performance` takes the physical met
columns while :mod:`plant.hazard.fragility` takes the indices. Mixing them up
is the error that produces a fragility curve calibrated against nothing, and
it is the first of the three lessons carried over in ``docs/ROADMAP.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = ["Peril", "PERILS", "MET_COLUMNS", "KEY_COLUMNS", "peril_for_column"]


class Peril(StrEnum):
    """The hazard families ``hzrd`` models, as ``plant`` refers to them."""

    WIND = "wind"
    SNOW = "snow"
    SNOW_SHEDDING = "snow_shedding"
    ICE = "ice"
    THERMAL_HEAT = "thermal_heat"
    THERMAL_COLD = "thermal_cold"
    THERMAL_SAG = "thermal_sag"
    SOIL = "soil"
    CORROSION = "corrosion"
    DROUGHT = "drought"
    WET_DRY = "wet_dry"
    FROST_HEAVE = "frost_heave"
    GALLOPING = "galloping"
    WIND_FATIGUE = "wind_fatigue"
    FLOOD = "flood"
    SALT_SPRAY = "salt_spray"
    TROPICAL_CYCLONE = "tropical_cyclone"


@dataclass(frozen=True)
class PerilSpec:
    """What a peril's index is, and what it may be used for.

    Parameters
    ----------
    column:
        The index column in ``hzrd``'s gold table for this family.
    measures:
        What the index is a measure of, in one line.
    normalized:
        ``True`` when the index is scaled against a climatology rather than
        carrying physical units. A normalized index orders sites; it does not
        drive physics.
    physical_inputs:
        The met columns a physical model of this peril needs instead. Empty
        when the peril has no performance channel and only reaches equipment
        through fragility.
    """

    column: str
    measures: str
    normalized: bool = True
    physical_inputs: tuple[str, ...] = ()


#: Transcribed from ``hzrd``'s per-hazard ``schemas.py``. The wind and soil
#: families publish their index as a bare ``hazard_index``, since each lives
#: in its own table; the rest prefix it with the family name.
PERILS: dict[Peril, PerilSpec] = {
    Peril.WIND: PerilSpec(
        column="hazard_index",
        measures="terrain-adjusted dynamic pressure against the local climatology",
        physical_inputs=("wind_speed", "wind_speed_gust_mps"),
    ),
    Peril.SNOW: PerilSpec(
        column="snow_hazard_index",
        measures="wet snow accretion load",
        physical_inputs=("precipitation", "mean_temperature", "snow_fraction"),
    ),
    Peril.SNOW_SHEDDING: PerilSpec(
        # A support model, not a hazard index: it publishes a probability in
        # a forecast window rather than a climatology-normalized index. This
        # entry was transcribed wrong first time round and
        # tests/test_hazard.py caught it against hzrd's own schema.
        column="shedding_probability",
        measures="probability that accreted snow releases in the forecast window",
        normalized=False,
        physical_inputs=("mean_temperature", "max_temperature"),
    ),
    Peril.ICE: PerilSpec(
        column="ice_hazard_index",
        measures="freezing rain ice load",
        physical_inputs=("precipitation", "mean_temperature"),
    ),
    Peril.THERMAL_HEAT: PerilSpec(
        column="thermal_heat_hazard_index",
        measures="heat accumulation above the local hot-day threshold",
        physical_inputs=("max_temperature", "mean_temperature"),
    ),
    Peril.THERMAL_COLD: PerilSpec(
        column="thermal_cold_hazard_index",
        measures="cold accumulation below the local freeze threshold",
        physical_inputs=("min_temperature",),
    ),
    Peril.THERMAL_SAG: PerilSpec(
        column="thermal_sag_hazard_index",
        measures="conductor temperature rise and the sag it causes",
        physical_inputs=("max_temperature", "wind_speed"),
    ),
    Peril.SOIL: PerilSpec(
        column="hazard_index",
        measures="soil saturation surplus from the water balance",
        physical_inputs=("precipitation",),
    ),
    Peril.CORROSION: PerilSpec(
        column="corrosion_hazard_index",
        measures="time of wetness and the corrosion it drives",
        physical_inputs=("time_of_wetness", "humidity"),
    ),
    Peril.DROUGHT: PerilSpec(
        column="drought_hazard_index",
        measures="water deficit",
        physical_inputs=("precipitation",),
    ),
    Peril.WET_DRY: PerilSpec(
        column="wet_dry_hazard_index",
        measures="wetting and drying cycles in the soil",
        physical_inputs=("wet_dry_cycles", "precipitation"),
    ),
    Peril.FROST_HEAVE: PerilSpec(
        column="frost_heave_hazard_index",
        measures="frost penetration and heave of a shallow foundation",
        physical_inputs=("min_temperature",),
    ),
    Peril.GALLOPING: PerilSpec(
        column="galloping_hazard_index",
        measures="the wind and ice combination that sets a conductor galloping",
    ),
    Peril.WIND_FATIGUE: PerilSpec(
        column="wind_fatigue_hazard_index",
        measures="accumulated cyclic wind loading",
    ),
    Peril.FLOOD: PerilSpec(
        column="flood_hazard_index", measures="inundation depth and duration"
    ),
    Peril.SALT_SPRAY: PerilSpec(
        column="salt_spray_hazard_index",
        measures="marine salt deposition on exposed surfaces",
    ),
    Peril.TROPICAL_CYCLONE: PerilSpec(
        column="tropical_cyclone_hazard_index",
        measures="cyclone track exposure and the wind field it brings",
    ),
}

#: The met columns every ``hzrd`` gold table carries alongside its index.
#: These are the physical ones, and they are what the performance models in
#: :mod:`plant.hazard.performance` actually run on.
MET_COLUMNS: tuple[str, ...] = (
    "min_temperature",
    "max_temperature",
    "mean_temperature",
    "precipitation",
    "humidity",
    "wind_speed",
)

#: What identifies a row. ``plant`` works on one site at a time, so the H3
#: keys are used to select a cell and then dropped; the date is what survives.
KEY_COLUMNS: tuple[str, ...] = (
    "h3_index_res9",
    "grid_cell_id",
    "h3_res7",
    "h3_res8",
    "date",
)


def peril_for_column(column: str) -> Peril:
    """Reverse the index-column mapping.

    Ambiguous for ``hazard_index``, which both the wind and soil families
    use, so that case raises rather than guessing. A caller reading a single
    table knows which family it came from; a caller that does not should not
    be guessing from a column name.
    """
    matches = [p for p, spec in PERILS.items() if spec.column == column]
    if not matches:
        raise KeyError(f"no peril publishes a column named {column!r}")
    if len(matches) > 1:
        raise KeyError(
            f"{column!r} is published by {[str(p) for p in matches]}; the family "
            "has to come from which table was read, not from the column name"
        )
    return matches[0]

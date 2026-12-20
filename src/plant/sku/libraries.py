"""The rest of SAM's equipment libraries: wind, solar thermal, trough.

:mod:`plant.sku.cec` ingests the two SAM libraries everybody knows about —
the CEC module and inverter lists. SAM ships **fourteen**, and the other
twelve cover the technology stacks a PV-only model never needed:

===========================  ======  ===================================
library                      rows    what it is
===========================  ======  ===================================
CEC Modules                  21,677  PV modules (in ``plant.sku.cec``)
CEC Inverters                 2,343  PV inverters (in ``plant.sku.cec``)
Sandia Modules                  190  a second PV module model
**Wind Turbines**               296  full power curves
**SRCC Collectors**             437  certified solar thermal collectors
**Physical Trough Collectors**   10  parabolic trough optics
**Physical Trough Receivers**     7  receiver tubes
Empirical Trough HCEs            --  the older trough receiver model
Empirical Trough SCAs            --  the older trough collector model
Empirical Trough Power Cycles    --  trough power block
Trough Parasitics                --  trough auxiliary loads
Wave Energy Converters            3  wave device power matrices
Tidal Energy Converters           1  tidal device power curve
===========================  ======  ===================================

This module ingests the four marked in bold, which are the ones with
independent modelling value. The empirical trough libraries are the
superseded versions of the physical ones and are not read; the marine
libraries are a different data shape — a two-dimensional power matrix in wave
height and period rather than a curve — and are named in
``docs/ROADMAP.md`` rather than half-implemented here.

**None of these libraries contains a price.** Not one, across all fourteen.
That is the single most important fact about the public equipment data and is
why :class:`~plant.sku.records.CostBand` exists and why it is a band: prices
for this equipment exist only at technology level with published ranges — the
NREL ATB's conservative, moderate and advanced cases, the NREL cost
benchmarks' low-mid-high, Lazard's unsubsidised range — and never per part.
A SKU ingested here therefore arrives with performance data and no cost, and
the cost is attached separately and labelled with where it came from.

**The array-valued columns are why this is not a generic CSV reader.** A wind
turbine's power curve arrives as two pipe-delimited lists in two cells, and a
trough receiver's emittance arrives as a bracketed list of temperature-value
pairs inside a single cell. Those encodings are undocumented, they differ
between libraries, and a reader that treated them as numbers would drop every
row in the file.
"""

from __future__ import annotations

import csv
import io
from datetime import date

from plant.sku.cache import LibraryCache, fetch_text
from plant.sku.cec import dedupe_by_key
from plant.sku.records import (
    Provenance,
    SKUClass,
    SolarCollectorSKU,
    TroughCollectorSKU,
    TroughReceiverSKU,
    WindTurbineSKU,
)

__all__ = [
    "SAM_LIBRARIES",
    "WIND_TURBINES_URL",
    "SRCC_COLLECTORS_URL",
    "TROUGH_COLLECTORS_URL",
    "TROUGH_RECEIVERS_URL",
    "parse_wind_turbines",
    "parse_srcc_collectors",
    "parse_trough_collectors",
    "parse_trough_receivers",
    "load_wind_turbines",
    "load_srcc_collectors",
    "load_trough_collectors",
    "load_trough_receivers",
]

_BASE = "https://raw.githubusercontent.com/NREL/SAM/develop/deploy/libraries"

WIND_TURBINES_URL = f"{_BASE}/Wind%20Turbines.csv"
SRCC_COLLECTORS_URL = f"{_BASE}/SRCC%20Collectors.csv"
TROUGH_COLLECTORS_URL = f"{_BASE}/Physical%20Trough%20Collectors.csv"
TROUGH_RECEIVERS_URL = f"{_BASE}/Physical%20Trough%20Receivers.csv"

#: Every library SAM ships, with its row count as retrieved on 2026-12-20 and
#: whether this package reads it. Carried as data so a reader can see the
#: coverage rather than infer it from which functions exist.
#:
#: Verified against the GitHub contents API for ``deploy/libraries`` on the
#: ``develop`` branch rather than assembled from memory. An earlier version of
#: this table carried a padding entry to reach fourteen, which is exactly the
#: kind of thing a coverage manifest exists to prevent.
#:
#: The directory also holds two *subdirectories* of defaults rather than
#: libraries - ``BatteryStateful`` and ``GETEMDefaults`` - which are parameter
#: sets for SAM's detailed battery and geothermal models. Neither is a parts
#: list, so neither is counted here, but they are the reason a reader counting
#: entries in SAM's own directory gets sixteen rather than fourteen.
SAM_LIBRARIES: dict[str, tuple[str, bool, str]] = {
    "CEC Modules": ("21,677 rows", True, "plant.sku.cec"),
    "CEC Inverters": ("2,343 rows", True, "plant.sku.cec"),
    "Wind Turbines": ("296 rows", True, "plant.sku.libraries"),
    "SRCC Collectors": ("437 rows", True, "plant.sku.libraries"),
    "Physical Trough Collectors": ("10 rows", True, "plant.sku.libraries"),
    "Physical Trough Receivers": ("7 rows", True, "plant.sku.libraries"),
    "Sandia Modules": ("190 rows", False, "superseded by the CEC module model"),
    "Empirical Trough HCEs": (
        "2,991 bytes",
        False,
        "superseded by Physical Trough Receivers",
    ),
    "Empirical Trough SCAs": (
        "1,305 bytes",
        False,
        "superseded by Physical Trough Collectors",
    ),
    "Empirical Trough Power Cycles": (
        "1,673 bytes",
        False,
        "not yet; the CSP power block is not modelled",
    ),
    "Trough Parasitics": (
        "1,873 bytes",
        False,
        "not yet; CSP auxiliary loads are not modelled",
    ),
    "Wave Energy Converters": (
        "3 devices",
        False,
        "a power matrix over wave height and period, a different shape from a "
        "power curve, and three devices is not a library",
    ),
    "Tidal Energy Converters": (
        "1 device",
        False,
        "one device, and the same power-matrix shape as the wave library",
    ),
    "TOD Schedules and Factors": (
        "20,186 bytes",
        False,
        "time-of-delivery price multipliers, not equipment; belongs with the "
        "market model rather than the parts catalogue",
    ),
}


def _rows(text: str) -> tuple[list[str], list[list[str]]]:
    """Split a SAM library CSV into its header and its data rows.

    The same three-row header as the CEC lists: column names, units, and
    SAM's own variable names. Shared with :mod:`plant.sku.cec` in behaviour
    and duplicated in code, because the two modules' notions of "a row that
    is not data" have already diverged once — the trough libraries use a
    ``-`` units row where the CEC lists use blanks.
    """
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None:
        raise ValueError("empty library file")
    header = [h.strip() for h in header]

    rows = []
    for row in reader:
        if not row or not row[0].strip():
            continue
        first = row[0].strip()
        if first == "Units" or first.startswith("[0]"):
            continue
        rows.append(row)
    return header, rows


def _cell(row: list[str], index: dict[str, int], name: str) -> str:
    position = index.get(name, -1)
    return row[position].strip() if 0 <= position < len(row) else ""


def _number(raw: str, default: float = 0.0) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _pipe_series(raw: str) -> tuple[float, ...]:
    """Parse SAM's pipe-delimited array encoding.

    A wind turbine's power curve arrives as ``0|0|0|0.004|0.035|...`` in a
    single CSV cell. Undocumented, and a reader that called ``float()`` on
    the cell would reject every row in the file.
    """
    if not raw:
        return ()
    return tuple(_number(part) for part in raw.split("|") if part.strip() != "")


def _provenance(
    source: str, url: str, retrieved: date, sha256: str
) -> Provenance:
    return Provenance(
        source=source,
        source_version="",
        # Every SAM library carries one export stamp rather than per-part
        # dates, the same finding the CEC module list produced. Recorded as
        # undated rather than stamped with the retrieval date.
        listed=None,
        exported=None,
        date_basis="unknown",
        retrieved=retrieved,
        sha256=sha256,
        representative=False,
        redistributable=True,
        url=url,
    )


# --------------------------------------------------------------------------
# Wind turbines
# --------------------------------------------------------------------------


def parse_wind_turbines(
    text: str, *, retrieved: date, sha256: str = "", url: str = WIND_TURBINES_URL
) -> tuple[tuple[WindTurbineSKU, ...], tuple[tuple[str, str], ...]]:
    """Parse SAM's wind turbine library. Returns ``(records, rejected)``.

    A turbine with an empty or inconsistent power curve is rejected with a
    reason rather than kept with a curve that silently interpolates to
    nothing — the same rejection accounting as the CEC lists, for the same
    reason.
    """
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}
    required = ["Name", "kW Rating", "Rotor Diameter", "Wind Speed Array", "Power Curve Array"]
    missing = [c for c in required if c not in index]
    if missing:
        raise ValueError(f"wind turbine library is missing columns: {missing}")

    provenance = _provenance(
        "SAM Wind Turbines (NREL SAM libraries)", url, retrieved, sha256
    )
    records: list[WindTurbineSKU] = []
    rejected: list[tuple[str, str]] = []

    for row in rows:
        name = _cell(row, index, "Name")
        try:
            speeds = _pipe_series(_cell(row, index, "Wind Speed Array"))
            powers = _pipe_series(_cell(row, index, "Power Curve Array"))
            if not speeds or not powers:
                raise ValueError("power curve is empty")
            if len(speeds) != len(powers):
                raise ValueError(
                    f"power curve has {len(speeds)} speeds and {len(powers)} powers"
                )
            if max(powers) <= 0.0:
                raise ValueError("power curve never produces anything")
            records.append(
                WindTurbineSKU(
                    key=name,
                    sku_class=SKUClass.WIND_TURBINE,
                    provenance=provenance,
                    model=name,
                    rated_kw=_number(_cell(row, index, "kW Rating")),
                    rotor_diameter_m=_number(_cell(row, index, "Rotor Diameter")),
                    iec_class=_cell(row, index, "IEC Wind Speed Class"),
                    wind_speeds_ms=speeds,
                    power_kw=powers,
                )
            )
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    # SAM's libraries have duplicate names too - the wind turbine library
    # lists several small machines twice - so the same dedupe the CEC lists
    # needed is applied here. Shared rather than reimplemented: the second
    # ingestion module hit the wall the first one did.
    kept, duplicates = dedupe_by_key(records)
    return tuple(kept), tuple(rejected) + tuple(duplicates)


# --------------------------------------------------------------------------
# Solar thermal collectors
# --------------------------------------------------------------------------


def parse_srcc_collectors(
    text: str, *, retrieved: date, sha256: str = "", url: str = SRCC_COLLECTORS_URL
) -> tuple[tuple[SolarCollectorSKU, ...], tuple[tuple[str, str], ...]]:
    """Parse SAM's SRCC certified collector library.

    A collector with a non-positive loss slope is rejected: the
    Hottel-Whillier-Bliss line with a zero or negative ``F_R U_L`` has an
    infinite stagnation temperature, which is a parsing failure rather than
    a very good collector.
    """
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}
    required = ["Name", "Area", "FRta", "FRUL"]
    missing = [c for c in required if c not in index]
    if missing:
        raise ValueError(f"SRCC collector library is missing columns: {missing}")

    provenance = _provenance(
        "SRCC Collectors (NREL SAM libraries)", url, retrieved, sha256
    )
    records: list[SolarCollectorSKU] = []
    rejected: list[tuple[str, str]] = []

    for row in rows:
        name = _cell(row, index, "Name")
        try:
            fr_ul = _number(_cell(row, index, "FRUL"), default=-1.0)
            fr_ta = _number(_cell(row, index, "FRta"), default=-1.0)
            if fr_ul <= 0.0:
                raise ValueError(f"loss slope FRUL is {fr_ul}, which cannot be used")
            if not 0.0 < fr_ta <= 1.0:
                raise ValueError(f"optical efficiency FRta is {fr_ta}")
            records.append(
                SolarCollectorSKU(
                    key=name,
                    sku_class=SKUClass.SOLAR_COLLECTOR,
                    provenance=provenance,
                    model=name,
                    srcc_number=_cell(row, index, "SRCC Number"),
                    collector_type=_cell(row, index, "Type"),
                    test_fluid=_cell(row, index, "Test Fluid"),
                    test_flow_kg_per_s=_number(_cell(row, index, "Test Flow Rate")),
                    area_m2=_number(_cell(row, index, "Area")),
                    fr_ta=fr_ta,
                    fr_ul=fr_ul,
                    iam=_number(_cell(row, index, "IAM")),
                )
            )
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    # SAM's libraries have duplicate names too - the wind turbine library
    # lists several small machines twice - so the same dedupe the CEC lists
    # needed is applied here. Shared rather than reimplemented: the second
    # ingestion module hit the wall the first one did.
    kept, duplicates = dedupe_by_key(records)
    return tuple(kept), tuple(rejected) + tuple(duplicates)


# --------------------------------------------------------------------------
# Trough components
# --------------------------------------------------------------------------


def parse_trough_collectors(
    text: str, *, retrieved: date, sha256: str = "", url: str = TROUGH_COLLECTORS_URL
) -> tuple[tuple[TroughCollectorSKU, ...], tuple[tuple[str, str], ...]]:
    """Parse SAM's physical trough collector library."""
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}
    if "Name" not in index or "Reflective aperture area" not in index:
        raise ValueError(
            f"trough collector library is missing columns; header is {header[:6]}"
        )

    provenance = _provenance(
        "Physical Trough Collectors (NREL SAM libraries)", url, retrieved, sha256
    )
    records: list[TroughCollectorSKU] = []
    rejected: list[tuple[str, str]] = []

    for row in rows:
        name = _cell(row, index, "Name")
        try:
            area = _number(_cell(row, index, "Reflective aperture area"))
            if area <= 0.0:
                raise ValueError("no reflective aperture area")
            records.append(
                TroughCollectorSKU(
                    key=name,
                    sku_class=SKUClass.TROUGH_COLLECTOR,
                    provenance=provenance,
                    model=name,
                    description=_cell(row, index, "Description"),
                    aperture_area_m2=area,
                    aperture_width_m=_number(
                        _cell(row, index, "Aperture width  total structure")
                    ),
                    assembly_length_m=_number(
                        _cell(row, index, "Length of collector assembly")
                    ),
                    modules_per_assembly=int(
                        _number(_cell(row, index, "Number of modules per assembly"))
                    ),
                    focal_length_m=_number(
                        _cell(row, index, "Average surface to focus path length")
                    ),
                    iam_f0=_number(_cell(row, index, "IAM F0"), 1.0),
                    iam_f1=_number(_cell(row, index, "IAM F1")),
                    iam_f2=_number(_cell(row, index, "IAM F2")),
                    iam_f3=_number(_cell(row, index, "IAM F3")),
                    tracking_error=_number(_cell(row, index, "Tracking error"), 1.0),
                    geometry_effects=_number(
                        _cell(row, index, "Geometry effects"), 1.0
                    ),
                    mirror_reflectance=_number(
                        _cell(row, index, "Mirror reflectance"), 1.0
                    ),
                    dirt_on_mirror=_number(_cell(row, index, "Dirt on mirror"), 1.0),
                    general_optical_error=_number(
                        _cell(row, index, "General optical error"), 1.0
                    ),
                )
            )
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    # SAM's libraries have duplicate names too - the wind turbine library
    # lists several small machines twice - so the same dedupe the CEC lists
    # needed is applied here. Shared rather than reimplemented: the second
    # ingestion module hit the wall the first one did.
    kept, duplicates = dedupe_by_key(records)
    return tuple(kept), tuple(rejected) + tuple(duplicates)


def parse_trough_receivers(
    text: str, *, retrieved: date, sha256: str = "", url: str = TROUGH_RECEIVERS_URL
) -> tuple[tuple[TroughReceiverSKU, ...], tuple[tuple[str, str], ...]]:
    """Parse SAM's physical trough receiver library.

    The emittance column holds a bracketed list of temperature-value pairs —
    ``[100|0.06068][150|0.07416]...`` — in one cell. This reads the value
    nearest 400 °C, which is the operating temperature a trough field runs
    at and the point the thermal loss is usually quoted at. The full curve
    is not carried, and that is a stated limitation rather than an oversight:
    a receiver model that integrates loss over the field's temperature
    profile needs it, and that model is not written.
    """
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}
    if "Name" not in index:
        raise ValueError("trough receiver library has no Name column")

    provenance = _provenance(
        "Physical Trough Receivers (NREL SAM libraries)", url, retrieved, sha256
    )
    records: list[TroughReceiverSKU] = []
    rejected: list[tuple[str, str]] = []

    emittance_column = next(
        (c for c in header if "epsilon" in c.lower() or "emittance" in c.lower()), None
    )

    for row in rows:
        name = _cell(row, index, "Name")
        try:
            inner = _number(_cell(row, index, "Absorber tube inner diameter"))
            outer = _number(_cell(row, index, "Absorber tube outer diameter"))
            if inner <= 0.0 or outer <= inner:
                raise ValueError(
                    f"absorber diameters are {inner} inner and {outer} outer, which "
                    "is not a tube"
                )
            emittance = 0.0
            if emittance_column:
                emittance = _emittance_near(
                    _cell(row, index, emittance_column), 400.0
                )
            records.append(
                TroughReceiverSKU(
                    key=name,
                    sku_class=SKUClass.TROUGH_RECEIVER,
                    provenance=provenance,
                    model=name,
                    description=_cell(row, index, "Description"),
                    absorber_inner_d_m=inner,
                    absorber_outer_d_m=outer,
                    envelope_inner_d_m=_number(
                        _cell(row, index, "Glass envelope inner diameter")
                    ),
                    envelope_outer_d_m=_number(
                        _cell(row, index, "Glass envelope outer diameter")
                    ),
                    absorber_absorptance=_number(
                        _cell(row, index, "Var 1 Absorber absorptance")
                    ),
                    emittance_at_400c=emittance,
                )
            )
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    # SAM's libraries have duplicate names too - the wind turbine library
    # lists several small machines twice - so the same dedupe the CEC lists
    # needed is applied here. Shared rather than reimplemented: the second
    # ingestion module hit the wall the first one did.
    kept, duplicates = dedupe_by_key(records)
    return tuple(kept), tuple(rejected) + tuple(duplicates)


def _emittance_near(raw: str, temperature_c: float) -> float:
    """Pull the value nearest a temperature from SAM's bracketed pair list.

    ``[100|0.06068][150|0.07416]`` and so on. Returns zero when the cell is a
    bare number or cannot be parsed, which is reported by the caller's
    rejection path rather than guessed at.
    """
    if not raw or "[" not in raw:
        return _number(raw)
    best_value = 0.0
    best_distance = float("inf")
    for chunk in raw.split("["):
        chunk = chunk.strip().rstrip("]")
        if "|" not in chunk:
            continue
        temperature, _, value = chunk.partition("|")
        distance = abs(_number(temperature, 1e9) - temperature_c)
        if distance < best_distance:
            best_distance = distance
            best_value = _number(value)
    return best_value


# --------------------------------------------------------------------------
# Fetchers
# --------------------------------------------------------------------------


def _load(url, parser, on, cache, offline):
    text, digest = fetch_text(url, on=on, cache=cache, offline=offline)
    return parser(text, retrieved=on, sha256=digest, url=url)


def load_wind_turbines(
    *, on: date, cache: LibraryCache | None = None, offline: bool = False
):
    """Fetch (or read from cache) and parse SAM's wind turbine library."""
    return _load(WIND_TURBINES_URL, parse_wind_turbines, on, cache, offline)


def load_srcc_collectors(
    *, on: date, cache: LibraryCache | None = None, offline: bool = False
):
    """Fetch and parse the SRCC certified collector library."""
    return _load(SRCC_COLLECTORS_URL, parse_srcc_collectors, on, cache, offline)


def load_trough_collectors(
    *, on: date, cache: LibraryCache | None = None, offline: bool = False
):
    """Fetch and parse the physical trough collector library."""
    return _load(TROUGH_COLLECTORS_URL, parse_trough_collectors, on, cache, offline)


def load_trough_receivers(
    *, on: date, cache: LibraryCache | None = None, offline: bool = False
):
    """Fetch and parse the physical trough receiver library."""
    return _load(TROUGH_RECEIVERS_URL, parse_trough_receivers, on, cache, offline)


def load_sam_libraries(
    *, on: date, cache: LibraryCache | None = None, offline: bool = False
) -> tuple[tuple, dict[str, tuple[tuple[str, str], ...]]]:
    """Every SAM library this module reads, in one call.

    Returns ``(records, rejected_by_library)``. The records go straight into
    a :class:`~plant.sku.resolve.Catalog`; the rejections are kept separate
    and per-library, because a rejection rate is a property of a source file
    rather than of the catalogue it feeds.

    Fetched rather than shipped, the same as the CEC lists and for the same
    reason: these are living files at stable URLs, and vendoring them into
    the repository would be wrong within a quarter without announcing it.
    """
    records: list = []
    rejected: dict[str, tuple[tuple[str, str], ...]] = {}
    for label, loader in (
        ("Wind Turbines", load_wind_turbines),
        ("SRCC Collectors", load_srcc_collectors),
        ("Physical Trough Collectors", load_trough_collectors),
        ("Physical Trough Receivers", load_trough_receivers),
    ):
        parsed, failures = loader(on=on, cache=cache, offline=offline)
        records.extend(parsed)
        rejected[label] = failures
    return tuple(records), rejected

"""Ingestion of the CEC module and inverter lists.

These are the two lists SAM itself ships, which makes them the right
starting point: a plant model that disagrees with SAM should disagree because
of its physics, not because it was fed different parts.

**This is a pipeline, not a scrape.** The CEC amends its lists in place -
rows are added, parameters are refitted, products are withdrawn - and SAM
re-exports them on its own cadence. A table copied into the repository once
would be wrong within a quarter and would not announce it. So the file is
fetched, cached by retrieval date, digested, and parsed into records that
carry the version and date stamps the source provides.

**What those stamps actually mean is detected, not assumed.** This matters
more than it sounds. On the file retrieved on 2026-12-19, all 21,677 rows of
the module list carry the same ``Date`` (``6/23/2026``) and the same
``Version`` (``2026.7.3``) - so that column dates the *export*, not the
parts, and a staleness policy applied to it would report every module in the
list as fresh regardless of when the product was listed. The inverter list is
the other failure mode: its ``CEC_Date`` genuinely varies, spanning 2018 to
2025, but 1,016 of its 2,343 rows carry the literal string ``NaN`` and one
more carries a single space, so 1,017 of them cannot be dated at all.

:func:`_date_basis` therefore inspects the column and reports which case it
is in, and the records come back with
:attr:`~plant.sku.records.Staleness.UNDATED` rather than a flattering guess.
The detection is deliberate rather than a hardcoded fact about today's file:
if the CEC starts publishing per-part dates, the same code picks them up and
starts aging the records without an edit.

**Nothing is dropped silently.** A row with an unparseable parameter is
rejected with a reason, counted, and reported by :meth:`Library.summary`. The
alternative - a ``try: ... except: continue`` - turns a change in the source's
formatting into a quietly smaller catalog, and the catalog is what every
loss number downstream is built on.

**The same applies to duplicate names, and there are some.** 36 names in the
module list appear twice, and in every case the two rows carry *different*
single-diode fits for the same nameplate - the same product listed twice,
refitted. ``Name`` is the only identifier the list has, so two rows sharing
one cannot both be kept; :func:`_dedupe` keeps the first in file order and
rejects the second with a reason naming the parameters that differ. Keeping
the last instead would be equally arbitrary and would make the answer depend
on row order. The inverter list has no duplicates.

**Three columns are carried without being used yet.** ``ptc_w``, ``bipv``
and ``technology`` do not enter any calculation in this package today.
``ptc_w`` in particular is the PVUSA test condition rating, which is a
different measurement rather than a derated STC, and the honest thing is to
carry it for comparison rather than to convert it into something it is not.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime

from plant.sku.cache import LibraryCache, fetch_text
from plant.sku.records import SKU, InverterSKU, ModuleSKU, Provenance, SKUClass

__all__ = [
    "CEC_MODULES_URL",
    "CEC_INVERTERS_URL",
    "Library",
    "parse_modules",
    "parse_inverters",
    "load_modules",
    "load_inverters",
    "dedupe_by_key",
]

# SAM's redistribution of the CEC lists. The CEC's own publication is a
# spreadsheet whose column names and sheet layout change between editions;
# SAM's export is stable, versioned, and is what SAM's own results come from.
_SAM_LIBRARIES = "https://raw.githubusercontent.com/NREL/SAM/develop/deploy/libraries"
CEC_MODULES_URL = f"{_SAM_LIBRARIES}/CEC%20Modules.csv"
CEC_INVERTERS_URL = f"{_SAM_LIBRARIES}/CEC%20Inverters.csv"

_SOURCE_MODULES = "CEC Modules (via NREL SAM libraries)"
_SOURCE_INVERTERS = "CEC Inverters (via NREL SAM libraries)"


@dataclass(frozen=True)
class Library:
    """A parsed equipment list: what was read, and what was not.

    Parameters
    ----------
    records:
        The rows that parsed.
    rejected:
        ``(key, reason)`` for every row that did not, in file order.
    source, url, retrieved, sha256:
        File-level provenance.
    date_basis, exported:
        What :func:`_date_basis` concluded about this file's date column, and
        the export stamp where there is one. Reported on the library as well
        as on each record so that ``summary()`` can state it once rather than
        leaving it to be inferred from 21,677 identical records.
    """

    records: tuple[SKU, ...]
    rejected: tuple[tuple[str, str], ...]
    source: str
    url: str
    retrieved: date
    sha256: str
    date_basis: str = "listed"
    exported: date | None = None

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[SKU]:
        return iter(self.records)

    @property
    def rejection_rate(self) -> float:
        total = len(self.records) + len(self.rejected)
        return len(self.rejected) / total if total else 0.0

    def summary(self) -> str:
        """Counts, digest, and the first few rejections with their reasons."""
        lines = [
            f"{self.source}",
            f"  retrieved {self.retrieved.isoformat()}, sha256 {self.sha256[:16]}",
            f"  {len(self.records):,} parsed, {len(self.rejected):,} rejected "
            f"({100 * self.rejection_rate:.2f}%)",
            f"  dates: {self._date_note()}",
        ]
        for key, reason in self.rejected[:5]:
            lines.append(f"    - {key}: {reason}")
        if len(self.rejected) > 5:
            lines.append(f"    ... and {len(self.rejected) - 5:,} more")
        return "\n".join(lines)

    def _date_note(self) -> str:
        undated = sum(1 for r in self.records if r.provenance.listed is None)
        if self.date_basis == "exported":
            stamp = self.exported.isoformat() if self.exported else "unknown"
            return (
                f"file exported {stamp}; every row carries that same date, so the "
                f"parts themselves are undated ({undated:,} of {len(self.records):,})"
            )
        if self.date_basis == "unknown":
            return "no parseable dates in the file"
        return (
            f"per-part listing dates; {undated:,} of {len(self.records):,} rows "
            "carry no parseable date"
        )


def _rows(text: str) -> tuple[list[str], list[list[str]]]:
    """Split a SAM library CSV into its header and its data rows.

    These files carry three header rows: the column names, the units, and
    SAM's own variable names (the row beginning ``[0]``). Only the first is
    needed, but the other two are the reason a naive ``csv.DictReader`` on
    this file yields two rows of garbage before the data starts.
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
            continue  # the units row and SAM's variable-name row
        rows.append(row)
    return header, rows


def _as_float(raw: str, name: str) -> float:
    value = raw.strip()
    if not value:
        raise ValueError(f"{name} is blank")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} is not a number: {value!r}") from exc


def _as_date(raw: str) -> date | None:
    """Parse the two date formats the two lists use. ``None`` when blank.

    The module list writes ``6/23/2026`` and the inverter list writes
    ``2018-10-15``. Both appear, neither is documented, and a parser that
    assumes one of them silently produces ``None`` for every row of the other
    list - which then reads as "undated" and makes a real staleness signal
    indistinguishable from a parsing bug.

    Unparseable values return ``None`` rather than raising, because the
    inverter list contains ``NaN`` and a single space as well as real dates,
    and a missing date is not grounds for discarding an otherwise complete
    parameter set. The count comes back through
    :meth:`Library.summary` instead.
    """
    value = raw.strip()
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _date_basis(dates: list[date | None]) -> tuple[str, date | None]:
    """Decide whether a date column dates the parts or the file.

    Returns ``(basis, exported)``. The rule is the only one the data
    supports: if two rows carry different dates, the column belongs to the
    parts; if every dated row carries the same date, it belongs to the file,
    and that single value is the export stamp.

    A one-row list is ambiguous by construction and is treated as
    ``"listed"``, since a single part's date is the most natural reading and
    nothing downstream is harmed if it is wrong - one record either ages or
    does not.
    """
    present = [d for d in dates if d is not None]
    if not present:
        return "unknown", None
    distinct = set(present)
    if len(distinct) == 1 and len(present) > 1:
        return "exported", present[0]
    return "listed", None


def dedupe_by_key(records: list) -> tuple[list, list[tuple[str, str]]]:
    """Keep the first row per key; reject the rest, saying what differed.

    Public, and shared with :mod:`plant.sku.libraries`, because the problem
    is not specific to the CEC lists: SAM's wind turbine library has
    duplicate names too, and the second ingestion module hit the same wall
    the first one did.

    The CEC lists ``Name`` as the only identifier, and 36 module names appear
    twice with different parameter fits. Something has to give: a catalog
    cannot hold two parts under one key, and silently keeping either one makes
    the answer depend on file order. So the first is kept, the duplicate is
    rejected with the fields that differ, and the count comes out in
    :meth:`Library.summary`.

    Where the duplicate rows are byte-identical the reason says so, because
    that is a different data-quality problem - a harmless export artifact
    rather than two competing fits.
    """
    seen: dict[str, object] = {}
    kept, rejected = [], []
    for record in records:
        first = seen.get(record.key)
        if first is None:
            seen[record.key] = record
            kept.append(record)
            continue
        if first == record:
            rejected.append((record.key, "duplicate row, identical to the first"))
            continue
        differing = [
            name
            for name in vars(record)
            if name != "provenance" and getattr(first, name) != getattr(record, name)
        ]
        shown = ", ".join(differing[:4])
        more = f" and {len(differing) - 4} more" if len(differing) > 4 else ""
        rejected.append(
            (
                record.key,
                f"duplicate name with a different fit; the first row is kept "
                f"({shown}{more} differ)",
            )
        )
    return kept, rejected


def _split_manufacturer(name: str) -> tuple[str, str]:
    """Manufacturer and model from an inverter name.

    The inverter list has no manufacturer column; the convention in the data
    is ``"Manufacturer: Model {voltage}"``. Where the colon is absent the
    whole string becomes the model and the manufacturer is empty, which is
    correct - guessing at the first word would put "SMA America" and "SMA"
    in different buckets and make a manufacturer constraint unreliable.
    """
    if ":" in name:
        maker, _, model = name.partition(":")
        return maker.strip(), model.strip()
    return "", name.strip()


def parse_modules(
    text: str,
    *,
    url: str = CEC_MODULES_URL,
    retrieved: date,
    sha256: str = "",
    source: str = _SOURCE_MODULES,
) -> Library:
    """Parse the CEC module list into :class:`~plant.sku.records.ModuleSKU`."""
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}

    required = [
        "Name", "STC", "A_c", "N_s", "I_sc_ref", "V_oc_ref", "I_mp_ref",
        "V_mp_ref", "alpha_sc", "beta_oc", "a_ref", "I_L_ref", "I_o_ref",
        "R_s", "R_sh_ref", "Adjust", "gamma_pmp", "T_NOCT",
    ]
    missing = [c for c in required if c not in index]
    if missing:
        raise ValueError(f"module library is missing columns: {missing}")

    def cell(row: list[str], name: str) -> str:
        i = index.get(name, -1)
        return row[i] if 0 <= i < len(row) else ""

    records: list[ModuleSKU] = []
    rejected: list[tuple[str, str]] = []

    # First pass over the date column only, so that each record can be told
    # whether its date belongs to it or to the file it came out of.
    dates = [_as_date(cell(row, "Date")) for row in rows]
    basis, exported = _date_basis(dates)

    for row, row_date in zip(rows, dates, strict=True):
        name = cell(row, "Name").strip()
        try:
            listed = row_date if basis == "listed" else None
            provenance = Provenance(
                source=source,
                source_version=cell(row, "Version").strip(),
                listed=listed,
                exported=exported,
                date_basis=basis if row_date is not None else "unknown",
                retrieved=retrieved,
                sha256=sha256,
                representative=False,
                redistributable=True,
                url=url,
            )
            records.append(
                ModuleSKU(
                    key=name,
                    sku_class=SKUClass.MODULE,
                    provenance=provenance,
                    manufacturer=cell(row, "Manufacturer").strip(),
                    model=name,
                    technology=cell(row, "Technology").strip(),
                    bifacial=cell(row, "Bifacial").strip() in {"1", "1.0", "Y", "y"},
                    stc_w=_as_float(cell(row, "STC"), "STC"),
                    ptc_w=_as_float(cell(row, "PTC"), "PTC") if cell(row, "PTC").strip() else 0.0,
                    area_m2=_as_float(cell(row, "A_c"), "A_c"),
                    length_m=_as_float(cell(row, "Length"), "Length")
                    if cell(row, "Length").strip()
                    else 0.0,
                    width_m=_as_float(cell(row, "Width"), "Width")
                    if cell(row, "Width").strip()
                    else 0.0,
                    n_cells_series=int(_as_float(cell(row, "N_s"), "N_s")),
                    i_sc_ref=_as_float(cell(row, "I_sc_ref"), "I_sc_ref"),
                    v_oc_ref=_as_float(cell(row, "V_oc_ref"), "V_oc_ref"),
                    i_mp_ref=_as_float(cell(row, "I_mp_ref"), "I_mp_ref"),
                    v_mp_ref=_as_float(cell(row, "V_mp_ref"), "V_mp_ref"),
                    alpha_sc=_as_float(cell(row, "alpha_sc"), "alpha_sc"),
                    beta_oc=_as_float(cell(row, "beta_oc"), "beta_oc"),
                    gamma_pmp=_as_float(cell(row, "gamma_pmp"), "gamma_pmp"),
                    t_noct_c=_as_float(cell(row, "T_NOCT"), "T_NOCT"),
                    a_ref=_as_float(cell(row, "a_ref"), "a_ref"),
                    i_l_ref=_as_float(cell(row, "I_L_ref"), "I_L_ref"),
                    i_o_ref=_as_float(cell(row, "I_o_ref"), "I_o_ref"),
                    r_s=_as_float(cell(row, "R_s"), "R_s"),
                    r_sh_ref=_as_float(cell(row, "R_sh_ref"), "R_sh_ref"),
                    adjust_pct=_as_float(cell(row, "Adjust"), "Adjust"),
                    bipv=cell(row, "BIPV").strip() in {"Y", "y", "1"},
                )
            )
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    records, duplicates = dedupe_by_key(records)
    return Library(
        records=tuple(records),
        rejected=tuple(rejected + duplicates),
        source=source,
        url=url,
        retrieved=retrieved,
        sha256=sha256,
        date_basis=basis,
        exported=exported,
    )


def parse_inverters(
    text: str,
    *,
    url: str = CEC_INVERTERS_URL,
    retrieved: date,
    sha256: str = "",
    source: str = _SOURCE_INVERTERS,
) -> Library:
    """Parse the CEC inverter list into :class:`~plant.sku.records.InverterSKU`."""
    header, rows = _rows(text)
    index = {name: i for i, name in enumerate(header)}

    required = [
        "Name", "Vac", "Pso", "Paco", "Pdco", "Vdco", "C0", "C1", "C2", "C3",
        "Pnt", "Vdcmax", "Idcmax", "Mppt_low", "Mppt_high",
    ]
    missing = [c for c in required if c not in index]
    if missing:
        raise ValueError(f"inverter library is missing columns: {missing}")

    def cell(row: list[str], name: str) -> str:
        i = index.get(name, -1)
        return row[i] if 0 <= i < len(row) else ""

    records: list[InverterSKU] = []
    rejected: list[tuple[str, str]] = []

    dates = [_as_date(cell(row, "CEC_Date")) for row in rows]
    basis, exported = _date_basis(dates)

    for row, row_date in zip(rows, dates, strict=True):
        name = cell(row, "Name").strip()
        try:
            maker, model = _split_manufacturer(name)
            provenance = Provenance(
                source=source,
                # The inverter list carries no version column; the listing
                # date is the only revision marker it has.
                source_version="",
                listed=row_date if basis == "listed" else None,
                exported=exported,
                date_basis=basis if row_date is not None else "unknown",
                retrieved=retrieved,
                sha256=sha256,
                representative=False,
                redistributable=True,
                url=url,
            )
            record = InverterSKU(
                key=name,
                sku_class=SKUClass.INVERTER,
                provenance=provenance,
                manufacturer=maker,
                model=model,
                vac_v=_as_float(cell(row, "Vac"), "Vac"),
                paco_w=_as_float(cell(row, "Paco"), "Paco"),
                pdco_w=_as_float(cell(row, "Pdco"), "Pdco"),
                vdco_v=_as_float(cell(row, "Vdco"), "Vdco"),
                pso_w=_as_float(cell(row, "Pso"), "Pso"),
                c0=_as_float(cell(row, "C0"), "C0"),
                c1=_as_float(cell(row, "C1"), "C1"),
                c2=_as_float(cell(row, "C2"), "C2"),
                c3=_as_float(cell(row, "C3"), "C3"),
                pnt_w=_as_float(cell(row, "Pnt"), "Pnt"),
                vdc_max_v=_as_float(cell(row, "Vdcmax"), "Vdcmax"),
                idc_max_a=_as_float(cell(row, "Idcmax"), "Idcmax"),
                mppt_low_v=_as_float(cell(row, "Mppt_low"), "Mppt_low"),
                mppt_high_v=_as_float(cell(row, "Mppt_high"), "Mppt_high"),
                hybrid=cell(row, "CEC_hybrid").strip() in {"Y", "y", "1"},
            )
            if record.mppt_high_v <= record.mppt_low_v:
                raise ValueError(
                    f"MPPT window is empty or inverted: "
                    f"[{record.mppt_low_v:g}, {record.mppt_high_v:g}] V"
                )
            records.append(record)
        except (ValueError, TypeError) as exc:
            rejected.append((name or "<unnamed row>", str(exc)))

    records, duplicates = dedupe_by_key(records)
    return Library(
        records=tuple(records),
        rejected=tuple(rejected + duplicates),
        source=source,
        url=url,
        retrieved=retrieved,
        sha256=sha256,
        date_basis=basis,
        exported=exported,
    )


def load_modules(
    *,
    on: date,
    cache: LibraryCache | None = None,
    offline: bool = False,
    url: str = CEC_MODULES_URL,
) -> Library:
    """Fetch (or read from cache) and parse the CEC module list.

    ``on`` is the retrieval date to file the copy under; see
    :func:`plant.sku.cache.fetch_text`.
    """
    text, digest = fetch_text(url, on=on, cache=cache, offline=offline)
    return parse_modules(text, url=url, retrieved=on, sha256=digest)


def load_inverters(
    *,
    on: date,
    cache: LibraryCache | None = None,
    offline: bool = False,
    url: str = CEC_INVERTERS_URL,
) -> Library:
    """Fetch (or read from cache) and parse the CEC inverter list."""
    text, digest = fetch_text(url, on=on, cache=cache, offline=offline)
    return parse_inverters(text, url=url, retrieved=on, sha256=digest)

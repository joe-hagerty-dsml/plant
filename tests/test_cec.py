"""Ingestion: the header rows, the rejections, the dates, and what they mean."""

from __future__ import annotations

from datetime import date

import pytest

from fixtures import (
    MODULES_CSV,
    MODULES_CSV_DATED,
    RETRIEVED,
    sample_inverters,
    sample_modules,
)
from plant.sku.cec import parse_inverters, parse_modules
from plant.sku.records import InverterSKU, ModuleSKU, SKUClass, Staleness


def test_header_rows_are_not_records():
    """The units row and SAM's variable-name row must not become parts."""
    library = sample_modules()
    keys = {record.key for record in library}
    assert "Units" not in keys
    assert not any(key.startswith("[0]") for key in keys)
    assert len(library) == 3  # four rows, one rejected


def test_parsed_values_keep_the_source_units():
    module = next(r for r in sample_modules() if r.key == "Ablytek 6MN6A270")
    assert isinstance(module, ModuleSKU)
    assert module.sku_class is SKUClass.MODULE
    assert module.manufacturer == "Ablytek"
    assert module.n_cells_series == 60
    assert module.stc_w == pytest.approx(270.0)
    # A/K and V/K, absolute; %/K for power; percent for Adjust. No rescaling.
    assert module.alpha_sc == pytest.approx(0.00486614)
    assert module.beta_oc == pytest.approx(-0.12118231)
    assert module.gamma_pmp == pytest.approx(-0.4509)
    assert module.adjust_pct == pytest.approx(12.009963538187574)


def test_a_bad_row_is_rejected_with_a_reason_not_dropped():
    """The whole point of the rejection list: a parse failure is visible."""
    library = sample_modules()
    assert len(library.rejected) == 1
    key, reason = library.rejected[0]
    assert key == "Heliene 60M305"
    assert "N_s" in reason and "blank" in reason
    assert library.rejection_rate == pytest.approx(0.25)
    assert "Heliene" in library.summary()


def test_blank_dimensions_are_not_a_rejection():
    """Length and width are not used by any model here, so a blank is fine.

    The distinction matters: rejecting on an unused column would throw away
    a complete parameter set over a cosmetic gap.
    """
    module = next(
        r for r in sample_modules() if r.key.startswith("Aptos Solar Technology")
    )
    assert module.length_m == 0.0
    assert module.width_m == 0.0
    assert module.bifacial is True
    assert module.area_m2 == pytest.approx(2.58)


def test_efficiency_is_derived_from_nameplate_and_area():
    module = next(
        r for r in sample_modules() if r.key.startswith("Aptos Solar Technology")
    )
    assert module.efficiency_stc == pytest.approx(605.0 / (2.58 * 1000.0))


def test_module_dates_are_detected_as_a_file_export_stamp():
    """Every row of the real module list carries the same date.

    So that column dates the export and not the parts, and the records must
    come back undated rather than uniformly fresh. This is the finding the
    detection exists for; see plant/sku/cec.py.
    """
    library = sample_modules()
    assert library.date_basis == "exported"
    assert library.exported == date(2026, 6, 23)
    assert all(record.provenance.listed is None for record in library)
    assert all(
        record.staleness(RETRIEVED) is Staleness.UNDATED for record in library
    )
    assert "undated" in library.summary()


def test_varying_dates_are_detected_as_per_part_listings():
    """The same code must age the records if the source ever dates them."""
    library = parse_modules(MODULES_CSV_DATED, retrieved=RETRIEVED, sha256="fixture")
    assert library.date_basis == "listed"
    assert library.exported is None

    old = next(r for r in library if r.key == "Ablytek 6MN6A280")
    assert old.provenance.listed == date(2019, 3, 14)
    # 2019 to 2026 is past the five-year module horizon.
    assert old.staleness(RETRIEVED) is Staleness.STALE

    recent = next(r for r in library if r.key == "Ablytek 6MN6A270")
    assert recent.provenance.listed == date(2026, 6, 23)
    assert recent.staleness(RETRIEVED) is Staleness.FRESH


def test_inverter_dates_are_per_part_and_some_are_unparseable():
    library = sample_inverters()
    assert library.date_basis == "listed"

    abb = next(r for r in library if r.key.startswith("ABB"))
    assert abb.provenance.listed == date(2018, 10, 15)
    assert abb.staleness(RETRIEVED) is Staleness.STALE  # eight years old

    # 'NaN' in the date column is not a date and is not an error either.
    central = next(r for r in library if "CPS-1250" in r.key)
    assert central.provenance.listed is None
    assert central.provenance.date_basis == "unknown"
    assert central.staleness(RETRIEVED) is Staleness.UNDATED


def test_inverter_manufacturer_is_split_only_where_unambiguous():
    library = sample_inverters()
    sma = next(r for r in library if r.key.startswith("SMA"))
    assert isinstance(sma, InverterSKU)
    assert sma.manufacturer == "SMA America"
    assert sma.model == "SB30-1SP-US-40 {208V}"


def test_an_inverted_mppt_window_is_rejected():
    """A window with its bounds the wrong way round would silently zero a design."""
    library = sample_inverters()
    rejected = dict(library.rejected)
    assert "Fictional: BAD-WINDOW {480V}" in rejected
    assert "MPPT window" in rejected["Fictional: BAD-WINDOW {480V}"]


def test_a_duplicate_name_with_a_different_fit_keeps_the_first_row():
    """36 module names in the real list appear twice, with different fits.

    Name is the only identifier the list has, so both cannot be kept. The
    first in file order wins and the second is rejected with the parameters
    that differ, because silently keeping either would make the answer depend
    on row order.
    """
    from fixtures import MODULES_CSV_DUPLICATE

    library = parse_modules(MODULES_CSV_DUPLICATE, retrieved=RETRIEVED)
    keys = [r.key for r in library]
    assert keys.count("Ablytek 6MN6A270") == 1

    kept = next(r for r in library if r.key == "Ablytek 6MN6A270")
    assert kept.a_ref == pytest.approx(1.5826946608006376)  # the first row's fit

    reasons = dict(library.rejected)
    assert "a_ref" in reasons["Ablytek 6MN6A270"]
    assert "duplicate name with a different fit" in reasons["Ablytek 6MN6A270"]


def test_an_identical_duplicate_row_is_reported_as_such():
    """A harmless export artifact, and a different problem from two fits."""
    from fixtures import MODULES_CSV_EXACT_DUPLICATE

    library = parse_modules(MODULES_CSV_EXACT_DUPLICATE, retrieved=RETRIEVED)
    reasons = dict(library.rejected)
    assert reasons["Ablytek 6MN6A270"] == "duplicate row, identical to the first"


def test_missing_required_columns_fail_loudly():
    """A reshaped source file must not parse into an empty catalog."""
    truncated = "\n".join(
        line.split(",I_sc_ref")[0] for line in MODULES_CSV.splitlines()[:4]
    )
    with pytest.raises(ValueError, match="missing columns"):
        parse_modules(truncated, retrieved=RETRIEVED)

    with pytest.raises(ValueError, match="missing columns"):
        parse_inverters("Name,Vac\nUnits,V\n[0],x\nfoo,208\n", retrieved=RETRIEVED)


def test_an_empty_file_is_an_error_not_an_empty_library():
    with pytest.raises(ValueError, match="empty library"):
        parse_modules("", retrieved=RETRIEVED)


def test_inverter_derived_quantities():
    central = next(r for r in sample_inverters() if "CPS-1250" in r.key)
    assert central.paco_w == pytest.approx(1146100.0)
    assert central.nominal_efficiency == pytest.approx(1146100.0 / 1.16222e6)
    assert 0.95 < central.nominal_efficiency < 1.0
    # 2.4 kW of night tare over 4,000 dark hours is 9.6 MWh, per unit.
    assert central.night_tare_mwh_per_year == pytest.approx(9.6)

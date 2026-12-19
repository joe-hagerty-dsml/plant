"""The resolver: filtering, deterministic ranking, and useful failure."""

from __future__ import annotations

from datetime import date

import pytest

from fixtures import sample_inverters, sample_modules
from plant.sku.records import SKU, Provenance, SKUClass, Staleness
from plant.sku.resolve import (
    AtLeast,
    AtMost,
    Between,
    Catalog,
    Contains,
    Exactly,
    Max,
    Min,
    Near,
    NoMatch,
    OneOf,
    default_catalog,
)

ASOF = date(2026, 12, 19)


def test_default_catalog_holds_the_shipped_tables_only():
    """Modules and inverters are fetched, not shipped.

    Everything else - the classes with no public list - ships, and the
    total is the sum of the classes present rather than a transcribed
    count, so growing the database does not break the test.
    """
    catalog = default_catalog()
    present = catalog.classes()
    assert SKUClass.TRANSFORMER in present
    assert SKUClass.CONDUCTOR in present
    assert SKUClass.BREAKER in present
    assert SKUClass.RELAY in present
    assert SKUClass.TRACKER in present
    # The two that come off the network must not be here.
    assert SKUClass.MODULE not in present
    assert SKUClass.INVERTER not in present
    assert len(catalog) == sum(len(catalog.all(k)) for k in present)


def test_every_shipped_part_is_marked_representative_and_priced_or_not():
    """A shipped part is a class representative, never a quote.

    Checked across the whole database rather than per table, because the
    flag is what a report keys off and a new table added without it would
    silently present a representative number as a specification.
    """
    catalog = default_catalog()
    for sku_class in catalog.classes():
        for record in catalog.all(sku_class):
            assert record.provenance.representative is True, record.key
            if record.cost is not None:
                # A cost that exists has to be traceable and dated.
                assert record.cost.source, record.key
                assert record.cost.year >= 2000, record.key


def test_resolve_picks_the_nearest_rating():
    catalog = default_catalog()
    found = catalog.resolve(
        SKUClass.TRANSFORMER, primary_kv=34.5, prefer=Near("kva", 2500)
    )
    assert found.key == "pad-2500-34.5-0.6"
    assert found.pct_z > 0 and found.load_loss_w > 0  # a real impedance, not a derate


def test_a_float_that_is_not_exactly_the_catalog_value_still_matches():
    """34.5 computed from a ratio is not 34.5 typed in, and must still resolve."""
    catalog = default_catalog()
    computed = 69.0 / 2.0  # 34.5, with a representation that differs in the last bit
    found = catalog.resolve(
        SKUClass.TRANSFORMER, primary_kv=computed, prefer=Near("kva", 1000)
    )
    assert found.key == "pad-1000-34.5-0.6"


def test_ranking_is_deterministic_on_ties():
    """Two equally good parts must resolve the same way on every run.

    2500 is exactly between the 2000 and 3000 kVA units, so the relative
    distances are 0.2 and 0.2 and only the key can break the tie.
    """
    catalog = Catalog().add(
        [
            r
            for r in default_catalog().all(SKUClass.TRANSFORMER)
            if r.kva in {2000.0, 3000.0}
        ]
    )
    first = catalog.resolve(SKUClass.TRANSFORMER, prefer=Near("kva", 2500))
    # Rebuild in the opposite insertion order; the answer must not change.
    reversed_catalog = Catalog().add(
        reversed(
            [
                r
                for r in default_catalog().all(SKUClass.TRANSFORMER)
                if r.kva in {2000.0, 3000.0}
            ]
        )
    )
    second = reversed_catalog.resolve(SKUClass.TRANSFORMER, prefer=Near("kva", 2500))
    assert first.key == second.key


def test_relative_distance_is_scale_free():
    """Near must not prefer small parts just because the catalog spans decades."""
    catalog = default_catalog()
    small = catalog.resolve(SKUClass.TRANSFORMER, prefer=Near("kva", 600))
    large = catalog.resolve(SKUClass.TRANSFORMER, prefer=Near("kva", 45000))
    assert small.kva == 500.0
    assert large.kva == 50000.0


@pytest.mark.parametrize(
    ("constraint", "predicate"),
    [
        (AtLeast(20000), lambda kva: kva >= 20000),
        (AtMost(1000), lambda kva: kva <= 1000),
        (Between(1000, 2000), lambda kva: 1000 <= kva <= 2000),
        (OneOf(500, 3000), lambda kva: kva in {500.0, 3000.0}),
    ],
)
def test_constraint_forms(constraint, predicate):
    """Asserted against the predicate, not against a transcribed set.

    A list of expected ratings would have to be edited every time the
    shipped table grows, and a test that needs editing when the data it
    reads changes is testing the data rather than the resolver.
    """
    catalog = default_catalog()
    population = catalog.all(SKUClass.TRANSFORMER)
    found = catalog.resolve_all(SKUClass.TRANSFORMER, kva=constraint)
    assert {r.key for r in found} == {r.key for r in population if predicate(r.kva)}
    assert found


def test_a_two_tuple_is_a_range():
    catalog = default_catalog()
    by_tuple = catalog.resolve_all(SKUClass.TRANSFORMER, kva=(1000, 2000))
    by_class = catalog.resolve_all(SKUClass.TRANSFORMER, kva=Between(1000, 2000))
    assert [r.key for r in by_tuple] == [r.key for r in by_class]


def test_string_constraints_ignore_case():
    catalog = default_catalog()
    assert catalog.resolve_all(SKUClass.CONDUCTOR, material="al")
    assert catalog.resolve_all(SKUClass.CONDUCTOR, material="AL")
    assert catalog.resolve_all(SKUClass.CONDUCTOR, material=Exactly("Al"))
    assert catalog.resolve_all(SKUClass.CONDUCTOR, model=Contains("awg"))


def test_constraints_can_use_derived_properties():
    """X/R is a property, not a field, and must still be constrainable.

    The alternative is storing X/R on the record, which is the thing
    TransformerSKU deliberately does not do.
    """
    catalog = default_catalog()
    stiff = catalog.resolve_all(SKUClass.TRANSFORMER, x_over_r=AtLeast(15))
    assert stiff and all(r.x_over_r >= 15 for r in stiff)
    assert all(r.kva >= 20000 for r in stiff)  # only the GSUs are that stiff


def test_max_and_min_objectives():
    catalog = default_catalog()
    ratings = [r.kva for r in catalog.all(SKUClass.TRANSFORMER)]
    assert catalog.resolve(SKUClass.TRANSFORMER, prefer=Max("kva")).kva == max(ratings)
    assert catalog.resolve(SKUClass.TRANSFORMER, prefer=Min("kva")).kva == min(ratings)
    lowest_loss = catalog.resolve(
        SKUClass.CONDUCTOR, material="Al", prefer=Min("r_ohm_per_km")
    )
    assert lowest_loss.size == "1000"


def test_no_match_reports_the_margin_on_each_constraint():
    """A failed lookup must say which constraint did the damage.

    'Nineteen parts match the voltage and none of them match the rating' is a
    different problem from 'no part matches the voltage', and a bare KeyError
    distinguishes neither.
    """
    catalog = default_catalog()
    with pytest.raises(NoMatch) as excinfo:
        catalog.resolve(SKUClass.TRANSFORMER, primary_kv=12.47, kva=(2400, 2600))

    error = excinfo.value
    message = str(error)
    assert "primary_kv" in message and "kva" in message
    # The rating constraint admits exactly one part on its own; the voltage
    # constraint admits none, and that is the one named as the culprit.
    assert error.per_constraint["kva in [2400, 2600]"][0] == 1
    assert error.per_constraint["primary_kv == 12.47"][0] == 0
    assert "primary_kv" in message.split("first constraint to empty the set:")[1]


def test_no_match_counts_the_whole_population():
    catalog = default_catalog()
    with pytest.raises(NoMatch) as excinfo:
        catalog.resolve(SKUClass.TRANSFORMER, kva=AtLeast(10**9))
    assert excinfo.value.population == len(catalog.all(SKUClass.TRANSFORMER))


def test_resolve_all_returns_empty_rather_than_raising():
    catalog = default_catalog()
    assert catalog.resolve_all(SKUClass.TRANSFORMER, kva=AtLeast(10**9)) == ()


def test_an_unknown_field_names_the_alternatives():
    catalog = default_catalog()
    with pytest.raises(AttributeError, match="kVA"):
        catalog.resolve(SKUClass.TRANSFORMER, kVA=2500)


def test_duplicate_keys_raise_rather_than_overwrite():
    """Two sources disagreeing about a key must not be resolved by load order."""
    catalog = default_catalog()
    with pytest.raises(ValueError, match="duplicate"):
        catalog.add(default_catalog().all(SKUClass.TRANSFORMER))


def test_near_duplicate_cec_names_are_distinct_keys():
    """The same inverter at three AC voltages is three parts, not a collision."""
    catalog = Catalog().add(sample_inverters().records)
    names = {r.key for r in catalog.all(SKUClass.INVERTER)}
    assert "ABB: PVI-30-OUTD-S-US-A {208V}" in names
    assert len(names) == len(catalog.all(SKUClass.INVERTER))


def test_require_fresh_filters_and_needs_a_date():
    catalog = Catalog().add(sample_inverters().records)
    with pytest.raises(ValueError, match="asof"):
        catalog.resolve_all(SKUClass.INVERTER, require_fresh=True)

    everything = catalog.resolve_all(SKUClass.INVERTER)
    current = catalog.resolve_all(SKUClass.INVERTER, asof=ASOF, require_fresh=True)
    assert len(current) < len(everything)
    assert all(
        r.staleness(ASOF) not in {Staleness.STALE, Staleness.UNDATED} for r in current
    )


def test_staleness_report_counts_each_state():
    catalog = Catalog().add(sample_modules().records).add(sample_inverters().records)
    report = catalog.staleness_report(ASOF)

    # Every module in the real list is undated; this is the fixture of record.
    modules = report[SKUClass.MODULE]
    assert modules[Staleness.UNDATED] == len(catalog.all(SKUClass.MODULE))
    assert sum(modules.values()) == len(catalog.all(SKUClass.MODULE))

    inverters = report[SKUClass.INVERTER]
    assert inverters[Staleness.STALE] >= 1  # the 2018 ABB unit
    assert inverters[Staleness.UNDATED] >= 1  # the 'NaN' date


def test_get_by_key_round_trips():
    catalog = default_catalog()
    assert catalog.get(SKUClass.TRANSFORMER, "pad-2500-34.5-0.6").kva == 2500.0
    with pytest.raises(NoMatch):
        catalog.get(SKUClass.TRANSFORMER, "no-such-part")


def test_all_is_in_key_order_regardless_of_insertion_order():
    records = list(default_catalog().all(SKUClass.CONDUCTOR))
    forward = Catalog().add(records).all(SKUClass.CONDUCTOR)
    backward = Catalog().add(reversed(records)).all(SKUClass.CONDUCTOR)
    assert [r.key for r in forward] == [r.key for r in backward]


def test_a_record_cannot_be_built_without_provenance():
    with pytest.raises(TypeError):
        SKU(key="k", sku_class=SKUClass.MODULE)  # type: ignore[call-arg]
    assert SKU(
        key="k", sku_class=SKUClass.MODULE, provenance=Provenance(source="s")
    ).provenance.source == "s"

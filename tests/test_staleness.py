"""The staleness policy: boundaries, the undated case, and reproducibility."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from plant.sku.records import (
    DEFAULT_STALENESS,
    SKU,
    Provenance,
    SKUClass,
    Staleness,
    StalenessPolicy,
)

POLICY = StalenessPolicy(warn_after_days=730, stale_after_days=1825)
ASOF = date(2026, 12, 19)


def _record(listed: date | None, sku_class: SKUClass = SKUClass.MODULE) -> SKU:
    return SKU(
        key="k",
        sku_class=sku_class,
        provenance=Provenance(source="test", listed=listed),
    )


@pytest.mark.parametrize(
    ("age_days", "expected"),
    [
        (0, Staleness.FRESH),
        (729, Staleness.FRESH),
        (730, Staleness.AGING),  # the horizon is exclusive at the bottom
        (1824, Staleness.AGING),
        (1825, Staleness.STALE),
        (10_000, Staleness.STALE),
    ],
)
def test_classification_boundaries(age_days: int, expected: Staleness):
    """The boundaries are where an off-by-one would hide, so they are pinned."""
    listed = ASOF - timedelta(days=age_days)
    assert POLICY.classify(listed, ASOF) is expected


def test_undated_is_its_own_state():
    """Not fresh, not stale: unmeasurable.

    Guessing fresh would flatter 21,676 CEC modules; guessing stale would
    condemn them. Both would be a claim the data does not support.
    """
    assert POLICY.classify(None, ASOF) is Staleness.UNDATED
    assert _record(None).staleness(ASOF) is Staleness.UNDATED


def test_a_future_date_is_fresh_rather_than_an_error():
    """A list stamped a week ahead of the clock is a data quirk, not a fault."""
    assert POLICY.classify(ASOF + timedelta(days=7), ASOF) is Staleness.FRESH


def test_staleness_requires_an_explicit_asof():
    """No clock reads, so a study gives the same answer when it is re-run."""
    record = _record(date(2020, 1, 1))
    with pytest.raises(TypeError):
        record.staleness()  # type: ignore[call-arg]


def test_policy_horizons_must_be_ordered_and_positive():
    with pytest.raises(ValueError, match="positive"):
        StalenessPolicy(warn_after_days=0, stale_after_days=100)
    with pytest.raises(ValueError, match="unreachable"):
        StalenessPolicy(warn_after_days=1000, stale_after_days=100)


def test_class_defaults_reflect_how_fast_each_class_turns_over():
    """Modules turn over fastest, transformers slowest. Not a free parameter.

    A transformer built to the 2016 DOE rule is the same part it was eight
    years ago; a 2019 module is below the current entry level on every
    parameter. The ordering is the claim, not the specific day counts.
    """
    module = DEFAULT_STALENESS[SKUClass.MODULE]
    inverter = DEFAULT_STALENESS[SKUClass.INVERTER]
    transformer = DEFAULT_STALENESS[SKUClass.TRANSFORMER]
    assert module.warn_after_days < inverter.warn_after_days
    assert inverter.warn_after_days < transformer.warn_after_days
    assert module.stale_after_days < transformer.stale_after_days


def test_every_class_has_a_policy():
    """A class with no policy would raise a KeyError deep inside a resolve."""
    assert set(DEFAULT_STALENESS) == set(SKUClass)


def test_the_class_policy_is_used_when_none_is_given():
    old = date(2020, 1, 1)  # ~2,544 days before ASOF
    as_module = _record(old, SKUClass.MODULE)
    as_transformer = _record(old, SKUClass.TRANSFORMER)
    assert as_module.staleness(ASOF) is Staleness.STALE
    assert as_transformer.staleness(ASOF) is Staleness.FRESH


def test_describe_states_provenance_and_staleness():
    record = _record(date(2024, 1, 1))
    text = record.describe(ASOF)
    assert "test" in text
    assert "2024-01-01" in text
    assert "aging" in text
    # Without an asof there is no staleness claim at all.
    assert "aging" not in record.describe()

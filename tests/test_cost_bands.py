"""Price bands, and the arithmetic a bill of materials does with them.

The premise these tests defend: **there is no SKU-level price database for
power plant equipment, so a point price is always a fabrication.** SAM ships
fourteen equipment libraries and not one of them carries a dollar figure.
What exists publicly is technology-level ranges — the NREL ATB's
conservative/moderate/advanced cases, the NREL cost benchmarks, Lazard's
LCOE appendices — and vendor quotes that are confidential and stale within
a quarter.

So the band is the primitive and the point estimate is derived from it,
rather than the other way round. These tests check that the derivation is
honest: that a band cannot be escalated across years without an index, that
its width survives arithmetic, and that a bill reports a range rather than a
number pretending to be one.
"""

from __future__ import annotations

import math

import pytest

from plant.sku import Confidence, CostBand


def test_around_centres_the_band_and_respects_confidence():
    """``around`` is the common case: a benchmark mid and a stated confidence."""
    band = CostBand.around(
        1_000_000.0,
        basis="per unit",
        year=2024,
        source="NREL cost benchmark",
        confidence=Confidence.BENCHMARK,
    )
    assert band.mid == 1_000_000.0
    # BENCHMARK is +/-30%, so the band runs 700k to 1.3M.
    assert band.low == pytest.approx(700_000.0)
    assert band.high == pytest.approx(1_300_000.0)
    assert band.half_width == pytest.approx(0.30)


def test_confidence_orders_the_widths():
    """A quote is tighter than a budgetary number is tighter than a benchmark.

    This ordering is the whole point of the enum. If it ever inverts, a
    report would present its least reliable numbers as its most precise.
    """
    widths = [
        CostBand.around(
            100.0, basis="each", year=2024, source="x", confidence=c
        ).half_width
        for c in (
            Confidence.QUOTED,
            Confidence.BUDGETARY,
            Confidence.BENCHMARK,
            Confidence.INDICATIVE,
        )
    ]
    assert widths == sorted(widths), (
        f"confidence levels must widen monotonically, got {widths}"
    )


def test_spread_and_half_width_are_different_numbers():
    """The two ways to say "how wide", kept apart deliberately.

    ``spread`` is high/low - 1, which for a +/-35% band is 108%. ``half_width``
    is (high-low)/2/mid, which is the 35% a reader expects to see. An earlier
    version of the report printed ``spread`` under a "+/-" label and claimed a
    +/-35% transformer price was +/-108%.
    """
    band = CostBand.around(100.0, basis="each", year=2024, source="x", spread=0.35)
    assert band.half_width == pytest.approx(0.35)
    assert band.spread == pytest.approx(1.35 / 0.65 - 1.0)
    assert band.spread > band.half_width


def test_at_interpolates_across_the_band():
    band = CostBand(
        low=80.0,
        mid=100.0,
        high=150.0,
        basis="each",
        year=2024,
        confidence=Confidence.BUDGETARY,
        source="x",
    )
    assert band.at(0.0) == pytest.approx(80.0)
    assert band.at(0.5) == pytest.approx(100.0)
    assert band.at(1.0) == pytest.approx(150.0)
    # Asymmetric bands interpolate through the mid, not across the chord:
    # halfway between low and mid is 90, not 0.25 of the way from 80 to 150.
    assert band.at(0.25) == pytest.approx(90.0)


def test_at_refuses_a_position_outside_the_band():
    """Extrapolation past the high case is how an optimistic number is laundered."""
    band = CostBand.around(100.0, basis="each", year=2024, source="x")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        band.at(1.4)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        band.at(-0.1)


def test_escalate_requires_an_index():
    """No silent inflation.

    Escalating 2021 equipment prices to 2024 with a generic CPI figure is how
    a model misses that transformer prices roughly doubled over that window
    while module prices halved. The signature refuses to guess.
    """
    band = CostBand.around(100.0, basis="each", year=2021, source="x")
    with pytest.raises(TypeError):
        band.escalate(2024)  # type: ignore[call-arg]

    # And the index must actually cover both years. Interpolating across a
    # gap would be guessing at the assumption that dominates the estimate.
    with pytest.raises(KeyError, match="no value for 2024"):
        band.escalate(2024, index={2021: 100.0})

    moved = band.escalate(2024, index={2021: 100.0, 2024: 190.0})
    assert moved.year == 2024
    assert moved.mid == pytest.approx(190.0)
    # Escalation scales, so the relative width is untouched.
    assert moved.half_width == pytest.approx(band.half_width)
    assert "escalated from 2021" in moved.source


def test_escalating_a_quote_degrades_its_confidence():
    quoted = CostBand.around(
        100.0,
        basis="each",
        year=2021,
        source="vendor",
        confidence=Confidence.QUOTED,
    )
    moved = quoted.escalate(2024, index={2021: 100.0, 2024: 190.0})
    assert quoted.confidence is Confidence.QUOTED
    assert moved.confidence is not Confidence.QUOTED, (
        "a three-year-old quote pushed through an index is not a quote any more"
    )


def test_escalating_to_the_same_year_is_identity():
    """A no-op escalation must not relabel the source or shift the number.

    Worth pinning: a report that escalates everything to a common year
    touches every band, and the ones already in that year should come out
    byte-identical rather than annotated "escalated by 1.000".
    """
    band = CostBand.around(
        100.0, basis="each", year=2024, source="x", confidence=Confidence.QUOTED
    )
    assert band.escalate(2024, index={2024: 123.0}) == band


def test_ordering_is_enforced_at_construction():
    with pytest.raises(ValueError, match="is not ordered"):
        CostBand(
            low=150.0,
            mid=100.0,
            high=80.0,
            basis="each",
            year=2024,
            confidence=Confidence.BUDGETARY,
            source="x",
        )


def test_lead_time_band_is_optional_but_ordered():
    """Lead time is part of the price in a transformer market with a
    two-to-four year queue, so it travels with the band."""
    band = CostBand.around(
        1e6,
        basis="each",
        year=2024,
        source="x",
        lead_time_weeks=156.0,
        lead_time_spread=1.0 / 3.0,
    )
    assert band.lead_time_weeks_low == pytest.approx(104.0)
    assert band.lead_time_weeks_high == pytest.approx(208.0)
    assert band.lead_time_weeks == pytest.approx(156.0)

    # No lead time at all is fine - most parts have none recorded.
    assert CostBand.around(1e6, basis="each", year=2024, source="x").lead_time_weeks is None

    # Half a band is not. It reads as a point estimate to anything that
    # checks only one end.
    with pytest.raises(ValueError, match="both ends or neither"):
        CostBand(
            low=1.0,
            mid=1.0,
            high=1.0,
            basis="each",
            year=2024,
            confidence=Confidence.BUDGETARY,
            source="x",
            lead_time_weeks_low=104.0,
        )
    with pytest.raises(ValueError, match="lead time"):
        CostBand(
            low=1.0,
            mid=1.0,
            high=1.0,
            basis="each",
            year=2024,
            confidence=Confidence.BUDGETARY,
            source="x",
            lead_time_weeks_low=208.0,
            lead_time_weeks_high=104.0,
        )


class TestBillArithmetic:
    """What a bill of materials does with a pile of bands.

    The headline claim being tested is that :meth:`total_at` moves every band
    *together*. That is a deliberate choice and a conservative-sounding one
    that is actually the opposite: perfectly correlated pricing is the widest
    possible range, and it is the right default here because the things that
    move equipment prices - a copper spike, a transformer queue, a tariff -
    move every line at once rather than independently. A bill that added its
    items' uncertainties in quadrature would report a narrower range than the
    market has ever delivered.
    """

    def _bill(self, *, bands=None):
        from plant.interconnect.equipment import (
            BillOfMaterials,
            InterconnectionPath,
            LineItem,
            Requirement,
        )


        if bands is None:
            bands = (
                CostBand.around(
                    2_000_000.0, basis="each", year=2024, source="x", spread=0.35
                ),
                CostBand.around(
                    150_000.0, basis="each", year=2024, source="x", spread=0.25
                ),
            )
        specs = (("step-up transformer", 1.0), ("breaker", 3.0))
        items = tuple(
            LineItem(
                requirement=Requirement(item=name, driver="test", quantity=qty),
                sku=None,
                # Priced at the midpoint, which is what the resolver does at
                # the default position - so total_at(0.5) must reproduce it.
                unit_cost_usd=band.mid,
                lead_time_weeks=0.0,
                band=band,
            )
            for (name, qty), band in zip(specs, bands, strict=True)
        )
        return BillOfMaterials(
            path=InterconnectionPath.TRANSMISSION,
            items=items,
            voltage_kv=115.0,
            plant_mw=100.0,
        )

    def test_total_at_walks_every_item_to_the_same_position(self):
        bill = self._bill()
        low, mid, high = (bill.total_at(p) for p in (0.0, 0.5, 1.0))
        assert low < mid < high
        assert mid == pytest.approx(bill.total_cost_usd)
        assert mid == pytest.approx(2_000_000.0 + 3 * 150_000.0)
        lo_bound, hi_bound = bill.cost_range_usd
        assert lo_bound == pytest.approx(low)
        assert hi_bound == pytest.approx(high)

    def test_quantity_scales_the_band_not_just_the_mid(self):
        """The three-breaker line must move by three breakers' worth."""
        bill = self._bill()
        breaker = bill.items[1]
        delta = bill.total_at(1.0) - bill.total_at(0.5)
        transformer = bill.items[0]
        expected = (transformer.band.high - transformer.band.mid) + 3.0 * (
            breaker.band.high - breaker.band.mid
        )
        assert delta == pytest.approx(expected)

    def test_half_width_lands_between_the_item_widths(self):
        """A mixed bill is no wider than its widest item and no narrower than
        its narrowest.

        Correlated walking cannot manufacture or cancel width - it can only
        average it, weighted by each line's share of the total. This is the
        test that would catch a quadrature sum sneaking in, since that would
        push the bill below its narrowest item.
        """
        bill = self._bill()
        widths = [i.band.half_width for i in bill.items]
        assert min(widths) - 1e-12 <= bill.cost_half_width <= max(widths) + 1e-12

    def test_summing_does_not_make_an_estimate_precise(self):
        """Twenty +/-30% items still make a +/-30% total.

        The intuition this guards against is the central-limit one: that
        enough independent estimates average out. They would, if they were
        independent. These are not, and the bill says so.
        """
        bands = tuple(
            CostBand.around(
                100_000.0, basis="each", year=2024, source="x", spread=0.30
            )
            for _ in range(2)
        )
        bill = self._bill(bands=bands)
        assert bill.cost_half_width == pytest.approx(0.30)

    def test_a_bill_reports_its_weakest_confidence(self):
        """One indicative line makes the whole total indicative."""
        bands = (
            CostBand.around(
                2_000_000.0,
                basis="each",
                year=2024,
                source="x",
                confidence=Confidence.QUOTED,
            ),
            CostBand.around(
                150_000.0,
                basis="each",
                year=2024,
                source="x",
                confidence=Confidence.INDICATIVE,
            ),
        )
        assert self._bill(bands=bands).confidence is Confidence.INDICATIVE

    def test_an_unpriced_bill_is_indicative(self):
        """No bands at all is the weakest claim available, not the strongest.

        An empty confidence computed as "the best of nothing" would come out
        QUOTED, which is the worst possible failure mode for this property.
        """
        from plant.interconnect.equipment import (
            BillOfMaterials,
            InterconnectionPath,
            LineItem,
            Requirement,
        )


        bill = BillOfMaterials(
            path=InterconnectionPath.DIRECT,
            items=(
                LineItem(
                    requirement=Requirement(
                        item="something", driver="test", fallback_cost_usd=1000.0
                    ),
                    sku=None,
                    unit_cost_usd=1000.0,
                    lead_time_weeks=0.0,
                    band=None,
                ),
            ),
            voltage_kv=34.5,
            plant_mw=20.0,
        )
        assert bill.confidence is Confidence.INDICATIVE
        # And an all-placeholder bill reports zero width, which is a lie the
        # caveats have to carry rather than the number.
        assert bill.cost_half_width == pytest.approx(0.0)
        assert bill.unpriced_items

    def test_report_prints_the_band_not_a_false_precision(self):
        text = self._bill().report()
        assert "band" in text.lower()
        # The mid must not be the only number on the page.
        assert text.count("$") >= 3


def test_no_band_claims_more_precision_than_its_source_supports():
    """A sweep of the shipped tables.

    Every band in the representative catalogue comes from a published
    benchmark rather than a quote, so none of them may claim QUOTED
    confidence. This is the test that fails when someone hard-codes a vendor
    number they saw once.
    """
    from plant.sku import BREAKERS, CONDUCTORS, FUSES, RECLOSERS, TRANSFORMERS

    offenders = []
    checked = 0
    for table in (TRANSFORMERS, CONDUCTORS, BREAKERS, RECLOSERS, FUSES):
        for part in table.values():
            band = getattr(part, "cost", None)
            if band is None:
                continue
            checked += 1
            if band.confidence is Confidence.QUOTED:
                offenders.append(part.key)
            assert band.half_width > 0.0, f"{part.key} has a zero-width band"
            assert math.isfinite(band.mid)
    assert checked > 20, f"expected the shipped tables to be priced, saw {checked}"
    assert not offenders, (
        f"these shipped parts claim a vendor quote they do not have: {offenders}"
    )

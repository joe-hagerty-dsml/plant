"""Time-current curves and coordination, which is where the SKU layer earns it.

A relay is not a number, it is a curve, and whether a plant's protection
coordinates is a property of the curves of every device in series. These tests
check the curve equations against their published constants, the fuse model
against the two-point fit it was built from, and the coordination logic
against the cases that are easy to get backwards — a fuse compared on the
wrong one of its two curves, or a device that never operates treated as one
that operates slowly.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.sku import SKUClass, default_catalog
from plant.sku.protection import (
    CTI_RELAY_FUSE,
    CTI_RELAY_RELAY,
    CurveShape,
    CurveStandard,
    DefiniteTime,
    FuseCurve,
    TimeCurrentCurve,
    coordination,
)
from plant.sku.switching import FUSES, K_LINK_EXPONENT, RELAYS


def a_relay(**kwargs) -> TimeCurrentCurve:
    defaults = {
        "standard": CurveStandard.IEEE,
        "shape": CurveShape.VERY_INVERSE,
        "pickup_a": 100.0,
        "time_dial": 1.0,
        "label": "relay",
    }
    return TimeCurrentCurve(**{**defaults, **kwargs})


# --------------------------------------------------------------------------
# The curve equations
# --------------------------------------------------------------------------


def test_the_ieee_very_inverse_curve_matches_its_published_constants():
    """``t = TD (A/((I/Is)^p - 1) + B)`` with A=19.61, B=0.491, p=2.

    Checked by evaluating the equation by hand at one point rather than
    against a captured value, so the test fails if the constants are edited
    and passes if the evaluator is rewritten.
    """
    relay = a_relay(pickup_a=100.0, time_dial=2.0)
    current = 500.0
    expected = 2.0 * (19.61 / ((current / 100.0) ** 2 - 1.0) + 0.491)
    assert relay.operating_time_s(current) == pytest.approx(expected)


def test_the_iec_form_has_no_constant_term():
    """The difference between the standards is not cosmetic.

    An IEC very-inverse curve and an IEEE one are different curves, and a
    coordination study that mixes them without noticing passes on paper.
    """
    iec = a_relay(standard=CurveStandard.IEC, shape=CurveShape.VERY_INVERSE)
    ieee = a_relay(standard=CurveStandard.IEEE, shape=CurveShape.VERY_INVERSE)
    current = 1000.0
    assert iec.operating_time_s(current) == pytest.approx(13.5 / ((10.0) ** 1 - 1.0))
    assert ieee.operating_time_s(current) != pytest.approx(
        iec.operating_time_s(current)
    )


def test_a_standard_that_does_not_define_a_shape_refuses_it():
    """IEEE has no 'inverse' and IEC has no 'moderately inverse'.

    Naming the available shapes rather than failing with a KeyError is the
    same convention as the SKU resolver: a caller who misremembered should
    be told what is there.
    """
    with pytest.raises(KeyError, match="does not define"):
        a_relay(standard=CurveStandard.IEEE, shape=CurveShape.INVERSE)
    with pytest.raises(KeyError, match="does not define"):
        a_relay(standard=CurveStandard.IEC, shape=CurveShape.MODERATELY_INVERSE)


def test_below_pickup_the_element_never_operates():
    """``inf``, not a large number.

    A coordination margin computed against a finite stand-in for "never"
    would be a number about nothing.
    """
    relay = a_relay(pickup_a=100.0)
    assert np.isinf(relay.operating_time_s(99.0))
    assert np.isinf(relay.operating_time_s(100.0))  # at pickup, not above
    assert np.isfinite(relay.operating_time_s(101.0))


def test_operating_time_falls_with_current_and_rises_with_time_dial():
    relay = a_relay()
    currents = np.array([150.0, 300.0, 1000.0, 5000.0])
    times = relay.operating_time_s(currents)
    assert np.all(np.diff(times) < 0)
    slow = a_relay(time_dial=5.0).operating_time_s(currents)
    assert np.all(slow > times)
    assert slow[0] / times[0] == pytest.approx(5.0)


def test_the_instantaneous_element_cuts_the_curve_off_flat():
    """Which is usually what decides coordination at high fault current."""
    relay = a_relay(instantaneous_a=2000.0, instantaneous_delay_s=0.02)
    assert relay.operating_time_s(1999.0) > 0.02
    assert relay.operating_time_s(2000.0) == pytest.approx(0.02)
    assert relay.operating_time_s(20000.0) == pytest.approx(0.02)


def test_the_minimum_time_floors_the_curve():
    """Only where the curve has no floor of its own.

    The IEEE form's ``B`` term is exactly that: a very-inverse curve
    asymptotes to ``TD * 0.491`` however large the current, so a 0.05 s
    minimum never binds on it. The IEC form has no ``B`` and goes to zero,
    which is where the setting matters - and noticing that difference is
    the reason the two standards are separate curves rather than one with a
    parameter.
    """
    ieee = a_relay(minimum_time_s=0.05)
    # Approaches TD*B from above and never reaches it, because the A term
    # only vanishes in the limit.
    asymptote = ieee.operating_time_s(100_000.0)
    assert 0.491 < asymptote < 0.4911

    iec = a_relay(
        standard=CurveStandard.IEC,
        shape=CurveShape.VERY_INVERSE,
        minimum_time_s=0.05,
    )
    assert iec.operating_time_s(100_000.0) == pytest.approx(0.05)


# --------------------------------------------------------------------------
# Fuses
# --------------------------------------------------------------------------


def test_a_fuse_has_two_curves_and_total_clear_is_the_slower():
    fuse = FUSES["fuse-65k-15kv"].curve()
    currents = np.array([130.0, 400.0, 1500.0])
    assert np.all(fuse.total_clear_s(currents) > fuse.min_melt_s(currents))
    # operating_time_s is total clear, because that is how long the circuit
    # is actually faulted.
    assert np.allclose(fuse.operating_time_s(currents), fuse.total_clear_s(currents))


def test_the_k_link_fit_reproduces_the_two_points_it_was_built_from():
    """10 s at twice rating, 0.1 s at ten times. The family fit, checked."""
    for rating in (25.0, 65.0, 200.0):
        fuse = FUSES[f"fuse-{rating:g}k-15kv"].curve()
        # The first point is exact by construction; the second is good to
        # the rounding of the published exponent, which is quoted to four
        # figures and stored to four.
        assert fuse.min_melt_s(2.0 * rating) == pytest.approx(10.0, rel=1e-9)
        assert fuse.min_melt_s(10.0 * rating) == pytest.approx(0.1, rel=1e-3)


def test_the_family_shares_one_exponent_and_differs_only_in_rating():
    small = FUSES["fuse-25k-15kv"]
    large = FUSES["fuse-200k-15kv"]
    assert small.min_melt_exponent == large.min_melt_exponent == K_LINK_EXPONENT
    ratio = large.min_melt_coefficient / small.min_melt_coefficient
    assert ratio == pytest.approx((200.0 / 25.0) ** K_LINK_EXPONENT, rel=1e-9)


def test_a_fuse_that_clears_before_it_melts_is_rejected():
    with pytest.raises(ValueError, match="cannot finish clearing"):
        FuseCurve(
            rated_a=65.0,
            min_melt_coefficient=2.0,
            min_melt_exponent=2.0,
            total_clear_coefficient=1.0,
            total_clear_exponent=2.0,
        )


def test_a_bigger_link_is_slower_at_the_same_current():
    currents = np.array([500.0])
    small = FUSES["fuse-25k-15kv"].curve().total_clear_s(currents)
    large = FUSES["fuse-200k-15kv"].curve().total_clear_s(currents)
    assert large[0] > small[0]


# --------------------------------------------------------------------------
# Coordination
# --------------------------------------------------------------------------


def test_a_slow_upstream_relay_coordinates_with_a_fast_downstream_one():
    upstream = a_relay(pickup_a=400.0, time_dial=4.0, label="upstream")
    downstream = a_relay(pickup_a=100.0, time_dial=0.5, label="downstream")
    result = coordination(upstream, downstream, max_current_a=5000.0)
    assert result.coordinates
    assert result.worst_margin_s > 0.0
    assert result.miscoordinated_range_a() is None
    assert "coordinates" in result.report()


def test_identical_devices_in_series_do_not_coordinate():
    """And the report says where, not just that."""
    same = a_relay(pickup_a=100.0, time_dial=1.0, label="both")
    result = coordination(same, same, max_current_a=5000.0)
    assert not result.coordinates
    assert result.worst_margin_s == pytest.approx(-CTI_RELAY_RELAY)
    band = result.miscoordinated_range_a()
    assert band is not None and band[0] < band[1]
    assert "DOES NOT COORDINATE" in result.report()


def test_the_margin_is_reported_at_every_current_not_just_the_worst():
    """"Fails between 600 A and 4 kA" is actionable; a single number is not."""
    upstream = a_relay(pickup_a=200.0, time_dial=1.0, label="up")
    downstream = a_relay(pickup_a=100.0, time_dial=0.9, label="down")
    result = coordination(upstream, downstream, max_current_a=8000.0)
    assert result.margin_s.shape == result.currents_a.shape
    assert result.upstream_s.shape == result.currents_a.shape
    assert result.worst_current_a in result.currents_a


def test_a_fuse_is_compared_on_the_right_one_of_its_two_curves():
    """Upstream on minimum melt, downstream on total clear.

    Getting this round the wrong way is the classic fuse-coordination error
    and is handled in the library rather than left to the caller, so the two
    comparisons must differ.
    """
    fuse = FUSES["fuse-100k-15kv"].curve()
    relay = a_relay(pickup_a=300.0, time_dial=2.0, label="relay")

    fuse_upstream = coordination(fuse, relay, max_current_a=4000.0)
    fuse_downstream = coordination(
        relay, fuse, max_current_a=4000.0, interval_s=CTI_RELAY_FUSE
    )
    # Upstream uses min melt, which is faster, so the margins differ.
    assert not np.allclose(
        fuse_upstream.upstream_s[np.isfinite(fuse_upstream.upstream_s)][:5],
        fuse_downstream.downstream_s[np.isfinite(fuse_downstream.downstream_s)][:5],
    )


def test_a_relay_that_cannot_see_what_the_upstream_clears_is_a_failure():
    """Not a pass. The upstream device is clearing a fault the downstream
    one does not respond to at all, which is a selectivity failure of a
    different kind and must not read as coordination."""
    upstream = a_relay(pickup_a=100.0, time_dial=1.0, label="up")
    blind = DefiniteTime(pickup_a=100_000.0, delay_s=0.5, label="blind")
    result = coordination(upstream, blind, currents_a=np.array([500.0, 2000.0]))
    assert not result.coordinates
    assert np.all(np.isneginf(result.margin_s))


def test_currents_neither_device_sees_are_trivially_selective():
    upstream = DefiniteTime(pickup_a=5000.0, delay_s=1.0, label="up")
    downstream = DefiniteTime(pickup_a=4000.0, delay_s=0.2, label="down")
    result = coordination(upstream, downstream, currents_a=np.array([100.0]))
    assert np.isinf(result.margin_s[0])
    assert result.coordinates


def test_a_definite_time_element_is_flat_and_that_is_the_problem():
    """An inverter-based plant protected only by its 1547 settings has no
    inverse curve to coordinate with, which is a real and common situation."""
    settings = DefiniteTime(pickup_a=1.2 * 1000.0, delay_s=0.16, label="1547")
    assert settings.operating_time_s(1199.0) == np.inf
    assert settings.operating_time_s(5000.0) == pytest.approx(0.16)
    assert settings.operating_time_s(50000.0) == pytest.approx(0.16)

    # A utility recloser's fast curve cannot be made selective against it at
    # high current, because the flat element does not get slower.
    recloser = a_relay(
        standard=CurveStandard.IEEE,
        shape=CurveShape.EXTREMELY_INVERSE,
        pickup_a=560.0,
        time_dial=1.0,
        label="utility recloser",
    )
    result = coordination(recloser, settings, max_current_a=10_000.0)
    assert not result.coordinates


def test_a_shipped_relay_lists_the_curve_standards_its_firmware_carries():
    """A relay with only IEC curves cannot be set to an IEEE characteristic,
    and a study that assumed otherwise has to be redone."""
    iec_only = RELAYS["relay-iec-only"]
    assert iec_only.curve_standards == ("IEC 60255-151",)
    assert "IEEE C37.112" not in iec_only.curve_standards
    assert "IEEE C37.112" in RELAYS["relay-generator-full"].curve_standards


# --------------------------------------------------------------------------
# What the records say about an interconnection
# --------------------------------------------------------------------------


def test_a_relay_reports_which_requested_elements_it_lacks():
    """The interconnection answer is "this relay cannot do 67 or 32", not "no"."""
    basic = RELAYS["relay-feeder-basic"]
    assert basic.has(50, 51)
    assert not basic.has(67)
    assert basic.missing(32, 51, 67) == (32, 67)

    interconnection = RELAYS["relay-interconnection-1547"]
    # The clause 6 complement: voltage, frequency, directional power, sync check.
    assert interconnection.has(27, 59, 81, 32, 25)


def test_only_the_generator_relay_has_what_a_synchronous_machine_needs():
    """Differential, loss of field, negative sequence, out of step."""
    generator = RELAYS["relay-generator-full"]
    assert generator.has(87, 40, 46, 78)
    for other in ("relay-feeder-basic", "relay-interconnection-1547"):
        assert RELAYS[other].missing(87, 40, 46, 78)


def test_a_breaker_can_be_rated_to_carry_what_it_cannot_break():
    """Which is why the two ratings are separate fields and separate checks."""
    catalog = default_catalog()
    breaker = catalog.get(SKUClass.BREAKER, "brk-38kv-1200a-31ka")
    assert breaker.withstands(31.0)
    assert not breaker.withstands(32.0)
    # Momentary withstand is higher, and asking the interrupting question
    # must not answer with it.
    assert breaker.close_latch_ka > breaker.interrupting_ka


def test_interrupting_time_feeds_the_coordinating_interval():
    """A five-cycle breaker costs 33 ms of margin a three-cycle one does not."""
    catalog = default_catalog()
    slow = catalog.get(SKUClass.BREAKER, "brk-15kv-1200a-25ka")
    fast = catalog.get(SKUClass.BREAKER, "brk-15kv-2000a-40ka")
    assert slow.interrupting_cycles > fast.interrupting_cycles
    assert slow.interrupting_time_s - fast.interrupting_time_s == pytest.approx(
        2.0 / 60.0
    )


def test_a_recloser_fast_curve_can_be_disabled_and_the_record_says_so():
    """Which is what a utility does when a generator is downstream: reclosing
    into an energized island damages machines."""
    catalog = default_catalog()
    normal = catalog.get(SKUClass.RECLOSER, "rec-15kv-560a")
    blocked = catalog.get(SKUClass.RECLOSER, "rec-38kv-800a-no-fast")
    assert normal.fast_operations > 0
    assert blocked.fast_operations == 0
    assert blocked.total_operations == 3
    # The first dead time is what decides whether islanding can be detected.
    assert normal.first_reclose_s < 1.0
    assert blocked.first_reclose_s >= 5.0


def test_a_metering_ct_and_a_protection_ct_are_not_interchangeable():
    """Accurate at load and saturating in a fault, or the reverse. A plant
    using one part for both duties has got one of them wrong."""
    catalog = default_catalog()
    protection = catalog.get(SKUClass.INSTRUMENT_TRANSFORMER, "ct-protection-2000-5")
    metering = catalog.get(SKUClass.INSTRUMENT_TRANSFORMER, "ct-metering-2000-5")
    assert protection.saturation_factor > 5 * metering.saturation_factor
    assert metering.revenue_grade and not protection.revenue_grade
    assert protection.burden_va > metering.burden_va

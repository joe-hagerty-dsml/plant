"""What the plant does to protection that was already there.

The load-bearing claim in this module is a circuit result — that plant infeed
reduces the current the utility's relay measures by ``Ip * Z2/(Zs+Z1+Z2)``
while raising the fault current by ``Ip * (Zs+Z1)/(Zs+Z1+Z2)``. That is
derivable, so the first test derives it independently by nodal analysis and
checks the module against it rather than against itself.

The rest pin behaviour that is easy to get backwards: that desensitization
grows with plant-to-fault impedance rather than shrinking, that a fault
upstream of the plant is refused rather than silently mismodelled, and that a
scheme already broken before the plant is not blamed on the plant.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.interconnect.coordination import (
    DESENSITIZATION_LIMIT_S,
    coordination_study,
    infeed_effect,
    screen_desensitization,
    screen_fuse_saving,
    screen_sympathetic_tripping,
)
from plant.interconnect.fault import PointOfInterconnection, contribution
from plant.sku import FUSES, RELAYS
from plant.sku.protection import (
    CurveShape,
    CurveStandard,
    DefiniteTime,
    TimeCurrentCurve,
)
from plant.tech.registry import build

VOLTAGE_KV = 12.47
FEEDER_OHM = 1.30


def a_poi(**kwargs) -> PointOfInterconnection:
    defaults = {
        "voltage_kv": VOLTAGE_KV,
        "utility_fault_mva": 150.0,
        "x_over_r": 4.0,
        "line_section_peak_mw": 8.0,
        "line_section_minimum_mw": 2.0,
    }
    return PointOfInterconnection(**{**defaults, **kwargs})


def a_plant(mw: float = 5.0):
    tech = build("bess_lfp", label=f"{mw} MW", power_w=mw * 1e6, energy_wh=mw * 4e6)
    return [contribution(tech, voltage_kv=VOLTAGE_KV, current_limit_pu=1.2)]


def a_relay(pickup_a: float = 600.0, time_dial: float = 1.0) -> TimeCurrentCurve:
    return TimeCurrentCurve(
        standard=CurveStandard.IEEE,
        shape=CurveShape.VERY_INVERSE,
        pickup_a=pickup_a,
        time_dial=time_dial,
        label="utility feeder 51",
    )


# --------------------------------------------------------------------------
# The current divider
# --------------------------------------------------------------------------


class TestInfeedDivider:
    def test_against_an_independent_nodal_solve(self):
        """Derive it a second way and compare.

        With the source ``V`` behind ``Zs``, the relay at the substation,
        ``Z1`` to the plant and ``Z2`` on to a bolted fault, and the plant as
        a current source ``Ip`` at its bus, KCL at the plant bus gives the
        node voltage directly. The relay current is then the source branch.
        This test solves that from scratch and checks the module reproduces
        it, rather than checking the module's formula against itself.
        """
        poi = a_poi()
        position, distance = 0.3, 1.0
        effect = infeed_effect(
            poi,
            a_plant(5.0),
            a_relay(),
            feeder_ohm=FEEDER_OHM,
            poi_position_pu=position,
            fault_distance_pu=distance,
        )

        z_s = abs(poi.source_impedance_ohm)
        z_1 = FEEDER_OHM * position
        z_2 = FEEDER_OHM * (distance - position)
        v_phase = VOLTAGE_KV / np.sqrt(3.0)  # kV, so currents come out in kA
        i_p = effect.plant_ka

        # Nodal: (V - Vpoi)/(Zs+Z1) + Ip = Vpoi/Z2
        a = z_s + z_1
        v_poi = (v_phase * z_2 + i_p * a * z_2) / (a + z_2)
        relay_exact = (v_phase - v_poi) / a
        fault_exact = v_poi / z_2

        assert effect.utility_seen_ka == pytest.approx(relay_exact, rel=1e-9)
        assert effect.total_fault_ka == pytest.approx(fault_exact, rel=1e-9)

    def test_kirchhoff_holds_at_the_plant_bus(self):
        """Relay current plus plant current is the fault current. If this ever
        fails the divider has been applied to the wrong branch."""
        effect = infeed_effect(
            a_poi(), a_plant(8.0), a_relay(), feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.4,
        )
        assert effect.utility_seen_ka + effect.plant_ka == pytest.approx(
            effect.total_fault_ka, rel=1e-9
        )

    def test_a_plant_at_the_fault_does_not_desensitize(self):
        """The limiting case that fixes the sign.

        A plant sitting at the fault feeds it locally; the source current is
        untouched and the relay never notices. Getting this backwards — and
        it is easy to, because intuition says a nearer plant matters more —
        inverts the whole result.
        """
        effect = infeed_effect(
            a_poi(),
            a_plant(20.0),
            a_relay(),
            feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.999,
            fault_distance_pu=1.0,
        )
        assert effect.desensitization < 0.01
        assert effect.extra_time_s < 0.005
        # And the fault current is still raised by nearly the whole plant.
        assert effect.total_fault_ka - effect.without_plant_ka == pytest.approx(
            effect.plant_ka, rel=0.01
        )

    def test_desensitization_grows_with_plant_to_fault_impedance(self):
        """The standard reach-reduction result, which is what validates the
        divider against the literature rather than against arithmetic."""
        values = [
            infeed_effect(
                a_poi(), a_plant(10.0), a_relay(), feeder_ohm=FEEDER_OHM,
                poi_position_pu=position,
            ).desensitization
            for position in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]
        assert values == sorted(values, reverse=True), values
        assert values[0] > 3.0 * values[-1]

    def test_desensitization_grows_with_plant_size(self):
        values = [
            infeed_effect(
                a_poi(), a_plant(mw), a_relay(), feeder_ohm=FEEDER_OHM,
                poi_position_pu=0.25,
            ).extra_time_s
            for mw in (1.0, 5.0, 10.0, 20.0)
        ]
        assert values == sorted(values)

    def test_extra_time_comes_off_the_curve_not_the_current_ratio(self):
        """The reason this module exists rather than a one-line ratio.

        The same fractional reduction in relay current costs wildly different
        amounts of time depending on where on the curve it lands. A plant
        producing a 4% current reduction near pickup costs far more than one
        producing 4% high on the curve, and only reading the curve shows it.
        """
        near_pickup = a_relay(pickup_a=2_900.0)
        well_above = a_relay(pickup_a=600.0)
        kwargs = {
            "feeder_ohm": FEEDER_OHM,
            "poi_position_pu": 0.25,
        }
        low = infeed_effect(a_poi(), a_plant(5.0), near_pickup, **kwargs)
        high = infeed_effect(a_poi(), a_plant(5.0), well_above, **kwargs)
        # Same plant, same network, so the same current reduction...
        assert low.desensitization == pytest.approx(high.desensitization, rel=1e-9)
        # ...and very different consequences.
        assert low.extra_time_s > 5.0 * high.extra_time_s


class TestInfeedRefusals:
    def test_a_fault_upstream_of_the_plant_is_refused(self):
        """There the plant contributes *through* the relay rather than around
        it, which is the opposite sign, and silently modelling it as though it
        were downstream would report desensitization where there is
        sensitization."""
        with pytest.raises(ValueError, match="upstream of the plant"):
            infeed_effect(
                a_poi(), a_plant(), a_relay(), feeder_ohm=FEEDER_OHM,
                poi_position_pu=0.8, fault_distance_pu=0.4,
            )

    def test_feeder_impedance_has_no_default(self):
        with pytest.raises(ValueError, match="no default"):
            infeed_effect(a_poi(), a_plant(), a_relay(), feeder_ohm=0.0)

    def test_coincident_plant_and_fault_is_refused(self):
        """``poi_position_pu == fault_distance_pu`` is a zero-impedance path
        from plant to fault, which divides by zero rather than meaning
        anything."""
        with pytest.raises(ValueError):
            infeed_effect(
                a_poi(), a_plant(), a_relay(), feeder_ohm=FEEDER_OHM,
                poi_position_pu=0.5, fault_distance_pu=0.5,
            )


# --------------------------------------------------------------------------
# The screens
# --------------------------------------------------------------------------


class TestDesensitizationScreen:
    def test_the_binding_limit_is_whichever_is_tighter(self):
        """A relay already at 2 s does not care about 100 ms; one at 150 ms
        does. Both limits are computed and the tighter binds."""
        slow = infeed_effect(
            a_poi(), a_plant(5.0), a_relay(time_dial=5.0), feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.25,
        )
        check = screen_desensitization(slow)
        # A 5.0 time dial puts the baseline well past 4 s, so 25% of it is
        # over a second and the absolute 100 ms limit binds.
        assert check.limit == pytest.approx(DESENSITIZATION_LIMIT_S)

        fast = infeed_effect(
            a_poi(), a_plant(5.0), a_relay(time_dial=0.1), feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.25,
        )
        fast_check = screen_desensitization(fast)
        assert fast_check.limit < DESENSITIZATION_LIMIT_S

    def test_a_relay_pushed_below_pickup_fails_with_infinite_margin(self):
        """Not a pass, and not a crash. A plant strong enough to drop the
        relay below pickup means the fault is not cleared by that relay at
        all, which is the worst outcome this screen has."""
        effect = infeed_effect(
            a_poi(),
            a_plant(40.0),
            a_relay(pickup_a=3_100.0),
            feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.1,
        )
        if effect.relay_still_picks_up:
            pytest.skip("this network does not push the relay below pickup")
        check = screen_desensitization(effect)
        assert not check.passed
        assert np.isinf(check.value)
        assert "below pickup" in check.why

    def test_the_check_is_in_seconds(self):
        """Because seconds are the unit a cable damage curve is written in.
        Reporting a current ratio would be reporting the input."""
        effect = infeed_effect(
            a_poi(), a_plant(5.0), a_relay(), feeder_ohm=FEEDER_OHM,
            poi_position_pu=0.25,
        )
        assert screen_desensitization(effect).units == "s"


class TestSympatheticTripping:
    def test_a_directional_element_resolves_it(self):
        """And the catalogue is what says whether the relay has one."""
        directional = next(
            (r for r in RELAYS.values() if not r.missing(67)), None
        )
        if directional is None:
            pytest.skip("no shipped relay carries ANSI 67")
        check = screen_sympathetic_tripping(
            directional, a_plant(20.0), feeder_pickup_a=600.0
        )
        assert check.passed
        assert "67" in check.why

    def test_without_one_the_question_is_whether_pickup_is_reached(self):
        """Two parts, both necessary: a relay lacking ANSI 67 is only a
        problem if the reverse current actually reaches pickup."""
        plain = RELAYS["relay-interconnection-1547"]
        assert plain.missing(67) == (67,)

        small = screen_sympathetic_tripping(
            plain, a_plant(1.0), feeder_pickup_a=600.0
        )
        assert small.passed, "1 MW cannot reach a 600 A pickup"

        large = screen_sympathetic_tripping(
            plain, a_plant(30.0), feeder_pickup_a=600.0
        )
        assert not large.passed
        assert "ANSI 67" in large.why

    def test_no_relay_at_all_is_not_a_pass(self):
        check = screen_sympathetic_tripping(
            None, a_plant(30.0), feeder_pickup_a=600.0
        )
        assert not check.passed
        assert "no relay specified" in check.why


class TestFuseSaving:
    def _fuse(self):
        return FUSES["fuse-100k-15kv"].curve()

    def _fast(self):
        return DefiniteTime(pickup_a=600.0, delay_s=0.05, label="fast curve")

    def test_a_scheme_already_broken_is_not_blamed_on_the_plant(self):
        """The distinction the first version of this function could not make.

        Every fuse-saving scheme has a crossover above which the fuse is
        faster than any fast curve. At a feeder-end fault of several kA the
        100 K fuse melts in milliseconds and the scheme cannot work with or
        without a plant, and saying the plant broke it would be wrong.
        """
        check, note = screen_fuse_saving(
            self._fast(), self._fuse(), a_plant(5.0), without_plant_ka=3.0
        )
        assert not check.passed
        assert note is not None
        assert "without the plant" in note

    def test_a_scheme_the_plant_does_break_carries_no_such_note(self):
        """Just below the crossover, the plant's contribution is what decides
        it — and that is a finding rather than a pre-existing condition."""
        check, note = screen_fuse_saving(
            self._fast(), self._fuse(), a_plant(1.0), without_plant_ka=0.70
        )
        assert not check.passed, "a 1 MW plant should break it at 700 A"
        assert note is None, "this one really is the plant's doing"

    def test_without_a_plant_the_scheme_works_below_the_crossover(self):
        check, note = screen_fuse_saving(
            self._fast(), self._fuse(), [], without_plant_ka=0.70
        )
        assert check.passed
        assert note is None

    def test_a_small_plant_is_enough(self):
        """The point of the whole module: this plant passes every
        conventional screen."""
        from plant.interconnect.screens import run_screens

        result = run_screens(a_poi(), 1.0, a_plant(1.0))
        assert all(c.passed for c in result.checks)

        check, note = screen_fuse_saving(
            self._fast(), self._fuse(), a_plant(1.0), without_plant_ka=0.70
        )
        assert not check.passed and note is None


# --------------------------------------------------------------------------
# The study
# --------------------------------------------------------------------------


class TestCoordinationStudy:
    def _study(self, **kwargs):
        defaults = {
            "utility_relay": a_relay(),
            "feeder_ohm": FEEDER_OHM,
            "poi_position_pu": 0.25,
        }
        return coordination_study(a_poi(), a_plant(5.0), **{**defaults, **kwargs})

    def test_unsupplied_pairs_are_noted_rather_than_passed(self):
        """A coordination study with an unexamined pair is not a coordination
        study, and silence would read as a pass."""
        study = self._study()
        joined = " ".join(study.notes)
        assert "No plant relay curve supplied" in joined
        assert "No downstream fuse supplied" in joined
        assert len(study.pairs) == 0

    def test_a_fuse_without_a_recloser_says_so(self):
        study = self._study(downstream_fuse=FUSES["fuse-100k-15kv"].curve())
        assert any("without a recloser" in n for n in study.notes)

    def test_the_report_names_the_failing_band_not_just_a_verdict(self):
        """Matching plant.sku.protection: 'miscoordinated from 600 A to 4 kA'
        is actionable and 'fails' is not."""
        plant_curve = TimeCurrentCurve(
            standard=CurveStandard.IEEE,
            shape=CurveShape.MODERATELY_INVERSE,
            pickup_a=350.0,
            time_dial=0.5,
            label="plant 51",
        )
        study = self._study(plant_relay_curve=plant_curve)
        text = study.report()
        assert "plant 51" in text
        failing = [p for p in study.pairs if not p.coordinates]
        if failing:
            assert "miscoordinated from" in text
            assert " A to " in text

    def test_the_study_records_its_own_assumptions(self):
        study = self._study()
        joined = " ".join(study.notes)
        assert "1.30 ohm" in joined
        assert "arithmetically" in joined

    def test_passed_requires_both_screens_and_pairs(self):
        """A study whose checks pass but whose device pairs do not is not a
        pass. Collapsing the two would hide the half that the utility cares
        about most."""
        plant_curve = TimeCurrentCurve(
            standard=CurveStandard.IEEE,
            shape=CurveShape.MODERATELY_INVERSE,
            pickup_a=350.0,
            time_dial=0.5,
            label="plant 51",
        )
        study = self._study(plant_relay_curve=plant_curve)
        if study.pairs and not all(p.coordinates for p in study.pairs):
            assert not study.passed

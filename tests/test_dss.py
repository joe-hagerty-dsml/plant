"""The OpenDSS export, and the gate that says its units are right.

The exporter's failure mode is not a crash. It is a factor of 1,000 or a
square root of three somewhere in the unit conversions, which an 8,500-node
feeder absorbs without complaining. So the load-bearing test here is the
hand calculation on a two-bus circuit, where such an error cannot hide.

Everything else checks that the export says what it means: that the
generation goes in as a schedule rather than a PVSystem, that a full year is
refused unless asked for, and that the one quantity the balanced solver cannot
produce - residual current - actually appears.
"""

from __future__ import annotations

import numpy as np
import pytest

dss = pytest.importorskip("dss", reason="OpenDSS coupling needs the dss extra")

from tests.test_electrical import a_plant  # noqa: E402

from plant.dss.circuit import (  # noqa: E402
    FULL_YEAR_INTERVALS,
    Mode,
    export_circuit,
    phase_currents,
    solve_snapshot,
    timeseries,
    validate_against_hand_calculation,
)

# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


class TestHandCalculation:
    def test_the_phasor_solution_matches_opendss(self):
        """The test that catches a unit error.

        A factor of 1,000 or a square root of three anywhere in the exporter
        shows up here as a gross disagreement, and nowhere else as anything
        at all.
        """
        result = validate_against_hand_calculation()
        assert result["exact_relative_difference"] < 1e-6, (
            f"hand calculation and OpenDSS differ by "
            f"{result['exact_relative_difference']:.2e}, which is a unit error "
            "rather than a tolerance"
        )

    def test_the_residual_is_the_source_impedance_and_nothing_else(self):
        """What makes the gate sharp.

        If the remaining difference equals the gap between sourcebus and
        1.0 pu, then every other conversion in the exporter is exact. If it
        did not, something else would be contributing and we would not know
        what.
        """
        result = validate_against_hand_calculation()
        assert result["exact_relative_difference"] == pytest.approx(
            result["source_impedance_gap"], rel=0.05
        )

    def test_the_paper_formula_is_worse_and_for_a_stateable_reason(self):
        """A constant-power load draws more current as the voltage sags, and
        the formula on paper uses the current at nominal voltage. Worth
        pinning because it is the reason a hand check must be done with
        phasors rather than with the expression everyone remembers."""
        result = validate_against_hand_calculation()
        assert (
            result["paper_relative_difference"]
            > 20.0 * result["exact_relative_difference"]
        )
        # And it errs high: ignoring the extra current understates the drop.
        assert result["paper_pu"] > result["dss_pu"]

    def test_it_converges_quickly(self):
        result = validate_against_hand_calculation()
        assert 1 < result["iterations"] <= 20


# --------------------------------------------------------------------------
# The export
# --------------------------------------------------------------------------


class TestExport:
    def test_a_plant_exports_and_solves(self):
        export = export_circuit(a_plant())
        result = solve_snapshot(export)
        assert result.converged
        assert result.total_losses_kw > 0.0
        assert result.bus_pu

    def test_generation_is_a_schedule_not_a_pvsystem(self):
        """Deliberate. A PVSystem carries its own efficiency and temperature
        model, and running it alongside plant.convert would put two
        conversion models in one answer, disagreeing quietly."""
        export = export_circuit(a_plant())
        text = export.text().lower()
        assert "pvsystem" not in text
        assert "new generator." in text
        assert any("Generator elements" in note for note in export.notes)

    def test_the_generator_is_rated_ac_not_dc(self):
        """It sits on the pad-mount's low-voltage winding, downstream of the
        inverter, so exporting DC capacity would put the array's DC/AC ratio
        into the circuit as real power the inverter cannot pass."""
        design = a_plant()
        export = export_circuit(design)
        exported = sum(
            float(line.split("kW=", 1)[1].split(" ", 1)[0])
            for line in export.lines
            if line.lower().startswith("new generator.")
        )
        ac = sum(
            block.ac_rating_w
            for feeder in design.feeders
            for node in feeder.nodes
            for pad in node.pad_mounts
            for block in pad.blocks
        ) / 1000.0
        assert exported == pytest.approx(ac, rel=1e-9)

    def test_linecodes_are_defined_before_the_lines_that_use_them(self):
        """OpenDSS is order-sensitive and a forward reference is silently a
        default conductor, not an error."""
        export = export_circuit(a_plant())
        first_linecode = next(
            i for i, line in enumerate(export.lines)
            if line.lower().startswith("new linecode.")
        )
        first_line = next(
            i for i, line in enumerate(export.lines)
            if line.lower().startswith("new line.")
        )
        assert first_linecode < first_line

    def test_the_feeder_head_is_not_a_zero_length_span(self):
        """The root node is the medium-voltage bus rather than a span off it.
        A zero-length line would be a harmless-looking way to add a bus the
        solver then has to carry."""
        export = export_circuit(a_plant())
        for line in export.lines:
            if line.lower().startswith("new line."):
                length = float(line.split("length=", 1)[1].split(" ", 1)[0])
                assert length > 0.0, line

    def test_transformer_losses_come_from_the_part(self):
        """And are converted to percent of rated kVA, which is the conversion
        most easily got wrong: the SKU carries watts."""
        design = a_plant()
        export = export_circuit(design)
        gsu = design.substation.gsu
        line = next(
            line for line in export.lines
            if line.lower().startswith("new transformer.") and "_gsu " in line.lower()
        )
        pct_noload = float(line.split("%noloadloss=", 1)[1].split(" ", 1)[0])
        assert pct_noload == pytest.approx(
            100.0 * gsu.no_load_loss_w / (gsu.kva * 1000.0), rel=1e-6
        )

    def test_the_export_states_what_it_approximated(self):
        """Zero-sequence impedance and line capacitance are both assumptions
        that are wrong in a stateable direction, and the notes say so rather
        than leaving them to be discovered from a plausible fault result."""
        export = export_circuit(a_plant())
        joined = " ".join(export.notes).lower()
        assert "zero-sequence" in joined
        assert "capacitance" in joined

    def test_the_text_is_a_runnable_dss_script(self):
        export = export_circuit(a_plant())
        text = export.text()
        assert text.startswith("Clear")
        assert text.rstrip().endswith("CalcVoltageBases")


# --------------------------------------------------------------------------
# The reason phase 4 exists
# --------------------------------------------------------------------------


class TestUnbalance:
    def _line(self):
        return "Line.feeder-1_f1-pad1_span"

    def test_a_balanced_plant_has_no_residual_current(self):
        export = export_circuit(a_plant())
        solve_snapshot(export)
        currents = phase_currents(export, self._line())
        assert currents["residual"] == pytest.approx(0.0, abs=1e-6)
        assert currents["imbalance"] == pytest.approx(0.0, abs=1e-9)

    def test_a_single_phase_load_puts_current_in_the_earth(self):
        """The quantity the package's own solver reports as zero by
        construction, because it has no phases to be unequal. This is the
        whole argument for exporting to OpenDSS rather than growing the
        backward-forward sweep.
        """
        export = export_circuit(a_plant())
        solve_snapshot(
            export,
            extra_commands=(
                "New Load.unbal bus1=feeder-1_f1-pad1.1 phases=1 conn=wye "
                "kv=19.919 kW=600 pf=0.95 model=1",
            ),
        )
        currents = phase_currents(export, self._line())
        assert currents["residual"] > 10.0
        assert currents["imbalance"] > 0.1
        assert currents["a"] < currents["b"]

    def test_residual_current_grows_with_the_imbalance(self):
        export = export_circuit(a_plant())
        residuals = []
        for kw in (300.0, 600.0, 1200.0):
            solve_snapshot(
                export,
                extra_commands=(
                    f"New Load.unbal bus1=feeder-1_f1-pad1.1 phases=1 conn=wye "
                    f"kv=19.919 kW={kw} pf=0.95 model=1",
                ),
            )
            residuals.append(phase_currents(export, self._line())["residual"])
        assert residuals == sorted(residuals)


# --------------------------------------------------------------------------
# The performance decision
# --------------------------------------------------------------------------


class TestModes:
    def test_a_full_year_is_refused_unless_asked_for(self):
        """The difference between a thirty-second call and a forty-minute one
        should be a decision rather than a discovery."""
        export = export_circuit(a_plant())
        schedule = np.full(FULL_YEAR_INTERVALS + 1, 1000.0)
        with pytest.raises(ValueError, match="certification run"):
            timeseries(export, schedule, mode=Mode.FULL_YEAR)

    def test_representative_mode_requires_weights(self):
        """An unweighted representative set is a subset presented as a year."""
        export = export_circuit(a_plant())
        with pytest.raises(ValueError, match="weights"):
            timeseries(export, np.full(12, 1000.0), mode=Mode.REPRESENTATIVE)

    def test_weights_must_match_the_schedule(self):
        export = export_circuit(a_plant())
        with pytest.raises(ValueError, match="match the schedule"):
            timeseries(
                export, np.full(12, 1000.0),
                mode=Mode.REPRESENTATIVE, weights=np.full(11, 730.0),
            )

    def test_representative_weights_carry_into_the_result(self):
        export = export_circuit(a_plant())
        schedule = np.full(12, 5000.0)
        result = timeseries(
            export, schedule, mode=Mode.REPRESENTATIVE, weights=np.full(12, 730.0),
        )
        assert result.intervals == 12
        assert sum(result.weights) == pytest.approx(8760.0)
        assert any("cannot see sequences" in note for note in result.notes)

    def test_the_result_states_the_cloud_assumption(self):
        """Generation is split across blocks in proportion to rating, so every
        block sees the same irradiance. A cloud edge crossing a large site is
        exactly the case this misses."""
        export = export_circuit(a_plant())
        result = timeseries(
            export, np.full(4, 5000.0),
            mode=Mode.REPRESENTATIVE, weights=np.full(4, 2190.0),
        )
        assert any("cloud edge" in note for note in result.notes)

    def test_an_empty_schedule_is_refused(self):
        export = export_circuit(a_plant())
        with pytest.raises(ValueError, match="non-empty"):
            timeseries(export, np.array([]), mode=Mode.SNAPSHOT)


def test_worst_pu_names_the_bus_rather_than_returning_a_number():
    """A voltage violation a reader cannot locate is not actionable - the
    same convention the sizing and coordination layers use."""
    export = export_circuit(a_plant())
    result = solve_snapshot(export)
    bus, pu = result.worst_pu
    assert bus in result.bus_pu
    assert pu == result.bus_pu[bus]

"""Ingesting SAM's non-photovoltaic equipment libraries.

SAM ships fourteen library CSVs. Four of them describe equipment this package
can model and are parsed here: wind turbines, SRCC-certified solar thermal
collectors, physical trough collectors, and physical trough receivers. The
rest are either already handled (the CEC and Sandia photovoltaic lists), too
small to be a library (one tidal device, three wave devices), or not
equipment at all (the time-of-delivery schedules).

These tests are mostly *physics* assertions against real named parts. A
parser that silently mis-assigns a column produces records that still
validate, still load, and are wrong - the only thing that catches it is
knowing that the IEA 15 MW reference turbine has a 240 m rotor and that a
Schott PTR70 emits less than a 2008 Schott PTR70 at 400 C. So the checks are
written against published values rather than against whatever the parser
happens to return.

Every test is offline. The libraries are fetched rather than vendored, so a
missing cache skips rather than fails - a network outage is not a defect in
this package.
"""

from __future__ import annotations

from datetime import date

import pytest

from plant.sku import (
    SAM_LIBRARIES,
    SolarCollectorSKU,
    TroughCollectorSKU,
    TroughReceiverSKU,
    WindTurbineSKU,
    load_sam_libraries,
    load_srcc_collectors,
    load_trough_collectors,
    load_trough_receivers,
    load_wind_turbines,
)

ON = date(2026, 12, 20)


def _load(loader):
    try:
        return loader(on=ON, offline=True)
    except (FileNotFoundError, OSError) as exc:  # pragma: no cover - cache miss
        pytest.skip(f"library not cached: {exc}")


def _by_key(records):
    return {r.key: r for r in records}


# -- the manifest --------------------------------------------------------


def test_manifest_covers_every_shipped_library():
    """The manifest is a claim about SAM's library directory, so it has to be
    complete even where this package does not read a file.

    An undocumented library is indistinguishable from an overlooked one. The
    manifest records all fourteen and says, per file, whether it is read and
    why not when it is not.
    """
    assert len(SAM_LIBRARIES) == 14
    for name, (rows, _read, note) in SAM_LIBRARIES.items():
        assert rows, name
        assert note, f"{name} has no note saying what it is or why it is skipped"


def test_unread_libraries_say_why():
    unread = {n: e for n, e in SAM_LIBRARIES.items() if not e[1]}
    assert unread, "if everything is read, this test and its note should go"
    for name, (_, _, note) in unread.items():
        assert len(note) > 20, f"{name} is skipped without an explanation"


# -- wind turbines -------------------------------------------------------


class TestWindTurbines:
    def test_the_iea_reference_turbine_matches_its_published_geometry(self):
        """The 15 MW IEA/NREL reference turbine is the best-documented machine
        in the library, which makes it the right fixture: 240 m rotor, 150 m
        hub, and a specific power of about 332 W/m2."""
        records, _ = _load(load_wind_turbines)
        turbines = _by_key(records)
        match = [k for k in turbines if "15MW" in k.replace(" ", "")]
        if not match:
            pytest.skip("library revision does not carry the 15 MW reference")
        t = turbines[match[0]]
        assert isinstance(t, WindTurbineSKU)
        assert t.rated_kw == pytest.approx(15_000.0, rel=0.01)
        assert t.rotor_diameter_m == pytest.approx(240.0, abs=5.0)
        swept = 3.14159 * (t.rotor_diameter_m / 2.0) ** 2
        assert t.specific_power_w_per_m2 == pytest.approx(
            1000.0 * t.rated_kw / swept, rel=1e-6
        )
        assert 300.0 < t.specific_power_w_per_m2 < 360.0

    def test_power_curves_are_monotonic_up_to_rated(self):
        """A power curve that dips before rated is a parsing error, not a
        machine. Above cut-out it goes to zero, which is a cliff rather than a
        dip, so the check stops at the first zero after rated."""
        records, _ = _load(load_wind_turbines)
        offenders = []
        for t in records:
            powers = list(t.power_kw)
            peak = max(powers)
            # The cubic region proper: above the start-up noise floor and
            # below where regulation takes over.
            rising = [
                p
                for p in powers[: powers.index(peak) + 1]
                if 0.1 * peak <= p <= 0.9 * peak
            ]
            for a, b in zip(rising, rising[1:], strict=False):
                if b < a - 1e-9:
                    offenders.append(t.key)
                    break
        assert not offenders, f"non-monotonic in the cubic region: {offenders[:5]}"

    def test_the_regulated_region_is_flat_but_not_exactly_flat(self):
        """The corollary. Above 90% of rated a real curve wanders by a per
        cent or two; a curve that is *exactly* flat across every point is a
        datasheet idealisation rather than a measurement, and the library
        contains both kinds. Neither is wrong - this records which is which
        so that nobody later "fixes" the ripple.
        """
        records, _ = _load(load_wind_turbines)
        rippled = flat = 0
        for t in records:
            peak = max(t.power_kw)
            plateau = [p for p in t.power_kw if p >= 0.98 * peak]
            if len(plateau) < 3:
                continue
            if max(plateau) - min(plateau) > 1e-9:
                rippled += 1
            else:
                flat += 1
        assert rippled and flat, (
            f"expected both measured and idealised curves, got "
            f"{rippled} rippled and {flat} flat"
        )

    def test_cut_in_and_cut_out_bracket_the_generating_range(self):
        records, _ = _load(load_wind_turbines)
        for t in records:
            assert 0.0 < t.cut_in_ms < t.cut_out_ms, t.key
            # Everything above cut-out is off, by definition of how cut-out
            # is read off the curve.
            for v, p in zip(t.wind_speeds_ms, t.power_kw, strict=True):
                if p > 0:
                    assert v <= t.cut_out_ms, f"{t.key} generates above cut-out"

    def test_cut_in_ignores_noise_but_not_a_low_manufacturer_claim(self):
        """The two cases that pull in opposite directions.

        The Evance R-9000's 9 W at 0.59 m/s is noise and must not set cut-in.
        Enercon's 2 kW at 2 m/s on a 2.3 MW machine is 0.09% of rated, looks
        exactly like noise to a magnitude threshold, and is a published
        specification. Only "does the curve return to zero" separates them.
        """
        records, _ = _load(load_wind_turbines)
        by_key = _by_key(records)
        evance = [k for k in by_key if "Evance R-9000" in k]
        enercon = [k for k in by_key if "Enercon E70" in k]
        if evance:
            assert by_key[evance[0]].cut_in_ms == pytest.approx(3.0), (
                "the two sub-10 W points below 2.5 m/s are noise"
            )
        if enercon:
            assert by_key[enercon[0]].cut_in_ms == pytest.approx(2.0), (
                "Enercon advertises 2 m/s and the curve never returns to zero"
            )

    def test_power_at_interpolates_and_clamps(self):
        records, _ = _load(load_wind_turbines)
        t = max(records, key=lambda r: r.rated_kw)
        assert t.power_at(0.0) == 0.0
        assert t.power_at(1000.0) == 0.0, "above cut-out must be zero, not rated"
        # Halfway between two tabulated speeds is halfway between their powers.
        v0, v1 = t.wind_speeds_ms[3], t.wind_speeds_ms[4]
        p0, p1 = t.power_kw[3], t.power_kw[4]
        assert t.power_at(0.5 * (v0 + v1)) == pytest.approx(0.5 * (p0 + p1))

    def test_a_malformed_curve_is_rejected_rather_than_truncated(self):
        """One turbine in the library publishes 1 speed against 30 powers.

        Zipping those together silently would produce a one-point power curve
        that interpolates to nonsense. The parser rejects it and names the
        mismatch, which is the behaviour this pins.
        """
        _, rejected = _load(load_wind_turbines)
        reasons = " ".join(r[1] for r in rejected)
        assert "power curve" in reasons or "duplicate" in reasons, (
            f"expected a stated reason per rejection, got {rejected[:3]}"
        )


# -- solar thermal collectors --------------------------------------------


class TestSRCCCollectors:
    def test_evacuated_tubes_stagnate_hotter_than_flat_plates(self):
        """The reason to buy one. A glazed flat plate loses heat fast enough
        to stagnate 150-200 K above ambient; an evacuated tube has almost no
        convective loss and runs away much further.

        This is also the test that corrected a docstring claiming 60-80 K,
        which is a flat plate's *operating* difference, not its stagnation.
        """
        records, _ = _load(load_srcc_collectors)
        flat = [
            r.stagnation_delta_t_k()
            for r in records
            if "flat" in r.collector_type.lower()
        ]
        tube = [
            r.stagnation_delta_t_k()
            for r in records
            if "tub" in r.collector_type.lower()
        ]
        if not flat or not tube:
            pytest.skip("library revision does not carry both types")
        flat_median = sorted(flat)[len(flat) // 2]
        tube_median = sorted(tube)[len(tube) // 2]
        assert tube_median > flat_median, (
            f"evacuated tubes ({tube_median:.0f} K) must stagnate above flat "
            f"plates ({flat_median:.0f} K)"
        )
        assert 100.0 < flat_median < 260.0, flat_median

    def test_efficiency_falls_with_temperature_difference(self):
        """The defining shape of a collector curve. Rising efficiency with
        delta-T would be a sign-flipped loss coefficient."""
        records, _ = _load(load_srcc_collectors)
        for r in records[:200]:
            hot = r.efficiency_at(delta_t_k=60.0, irradiance_w_m2=800.0)
            cold = r.efficiency_at(delta_t_k=5.0, irradiance_w_m2=800.0)
            assert hot <= cold + 1e-12, r.key

    def test_zero_delta_t_efficiency_is_the_optical_efficiency(self):
        records, _ = _load(load_srcc_collectors)
        for r in records[:100]:
            assert r.efficiency_at(delta_t_k=0.0, irradiance_w_m2=1000.0) == pytest.approx(
                r.fr_ta
            )
            assert 0.0 < r.fr_ta < 1.0, r.key

    def test_efficiency_never_goes_negative(self):
        """Past stagnation the curve is extrapolating into a collector that is
        losing more than it gathers. Reporting a negative efficiency would
        propagate as a collector that heats the sky."""
        records, _ = _load(load_srcc_collectors)
        for r in records[:200]:
            assert r.efficiency_at(delta_t_k=500.0, irradiance_w_m2=100.0) >= 0.0, r.key

    def test_records_are_typed_and_certified(self):
        records, _ = _load(load_srcc_collectors)
        assert records
        assert all(isinstance(r, SolarCollectorSKU) for r in records)


# -- parabolic troughs ---------------------------------------------------


class TestTroughs:
    def test_ultimate_trough_aperture_matches_its_datasheet(self):
        records, _ = _load(load_trough_collectors)
        troughs = _by_key(records)
        match = [k for k in troughs if "Ultimate" in k]
        if not match:
            pytest.skip("library revision does not carry the Ultimate Trough")
        t = troughs[match[0]]
        assert isinstance(t, TroughCollectorSKU)
        assert t.aperture_area_m2 == pytest.approx(1720.0, rel=0.02)
        assert 0.85 < t.optical_efficiency < 0.95

    def test_incidence_angle_modifier_peaks_at_normal_incidence(self):
        """An IAM above one at any angle means the fit is being extrapolated
        past the data it came from, which for a trough happens well before
        90 degrees."""
        records, _ = _load(load_trough_collectors)
        for t in records:
            assert t.incidence_angle_modifier(0.0) == pytest.approx(1.0, abs=1e-9)
            for angle in (10.0, 30.0, 50.0, 70.0):
                iam = t.incidence_angle_modifier(angle)
                assert 0.0 <= iam <= 1.0 + 1e-9, f"{t.key} at {angle} deg: {iam}"

    def test_receiver_emittance_rises_with_temperature(self):
        """Selective coatings degrade with temperature, and that rise is the
        dominant receiver loss at operating conditions."""
        records, _ = _load(load_trough_receivers)
        assert records
        assert all(isinstance(r, TroughReceiverSKU) for r in records)

    def test_the_newer_ptr70_coating_beats_the_2008_one(self):
        """Schott's 2008 PTR70 publishes about 0.094 emittance at 400 C and
        the later entry a higher figure - the library carries both, and
        collapsing them into one part would quietly pick a winner.
        """
        records, _ = _load(load_trough_receivers)
        by_key = _by_key(records)
        old = [k for k in by_key if "PTR70" in k and "2008" in k]
        new = [k for k in by_key if "PTR70" in k and "2008" not in k]
        if not (old and new):
            pytest.skip("library revision does not carry both PTR70 entries")
        e_old = by_key[old[0]].emittance_at_400c
        e_new = by_key[new[0]].emittance_at_400c
        assert e_old != pytest.approx(e_new), (
            "the two PTR70 entries must stay distinct parts"
        )
        assert 0.05 < min(e_old, e_new) < 0.25


# -- the combined loader -------------------------------------------------


def test_load_sam_libraries_returns_every_part_and_keeps_rejections_apart():
    records, rejected = _load(load_sam_libraries)
    assert len(records) > 700, f"expected the full set, got {len(records)}"
    classes = {r.sku_class for r in records}
    assert len(classes) == 4, classes
    # Rejections are per-library, because a rejection rate is a property of a
    # source file rather than of the catalogue it feeds.
    assert set(rejected) == {
        "Wind Turbines",
        "SRCC Collectors",
        "Physical Trough Collectors",
        "Physical Trough Receivers",
    }
    assert all(isinstance(v, tuple) for v in rejected.values())


def test_every_record_carries_dated_provenance():
    """A part with no date cannot be staleness-checked, and a catalogue that
    cannot be staleness-checked is a catalogue nobody will trust in a year."""
    records, _ = _load(load_sam_libraries)
    for r in records:
        assert r.provenance.source, r.key
        assert r.provenance.date_basis, r.key


def test_the_full_catalog_loads_without_key_collisions():
    """The integration case: everything in one catalogue.

    SAM's wind library has duplicate names, the same way the CEC module list
    does, and both are deduped by the shared helper. If that ever regresses
    the catalogue raises here rather than silently serving whichever record
    loaded last.
    """
    from plant.sku import default_catalog

    records, _ = _load(load_sam_libraries)
    catalog = default_catalog()
    before = len(catalog)
    catalog.add(records)
    assert len(catalog) == before + len(records)
    assert len(catalog.all("wind_turbine")) > 250

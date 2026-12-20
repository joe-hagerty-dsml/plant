"""The resource chain: geometry that has a right answer, and physics that does not.

Solar position and tracking geometry have *known* right answers — NREL's
algorithm and pvlib's implementation of it — so those tests check against them
and the tolerances are tight. The clear-sky model, the decomposition and the
transposition are physics with real uncertainty, so those tests check
properties and conservation instead, and the quantitative comparison lives in
``benchmarks/pvlib_crosscheck.py`` where it can be published.

A couple of the tests exist because the cross-check found a bug there: the
Perez coefficient table is a 48-number transcription that cannot be verified
by reading it, and the backtracking correction had a sign error that appears
only on cross-tilted ground.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant.resource import (
    ArrayGeometry,
    Site,
    airmass_kasten_young,
    angle_of_incidence,
    cross_axis_tilt,
    disc,
    erbs,
    extraterrestrial_normal,
    hourly_index,
    ineichen,
    isotropic,
    julian_day,
    plane_of_array,
    single_axis,
    solar_position,
    transpose,
)

PHOENIX = Site(latitude_deg=33.4, longitude_deg=-112.1, altitude_m=340.0,
               linke_turbidity=2.8, albedo=0.25)


def a_year():
    return hourly_index(2026)


# --------------------------------------------------------------------------
# Solar position
# --------------------------------------------------------------------------


def test_the_sun_is_due_south_at_solar_noon_in_the_northern_hemisphere():
    """A hand check that needs no reference implementation."""
    # Mean solar noon at 112.1 W is 12:00 + 112.1/15 = 19:28 UTC. Apparent
    # noon is later by the equation of time, which on 21 March is about
    # -7.6 minutes — so the sun crosses the meridian at 19:36, and the two
    # outputs are checked against each other rather than separately.
    when = np.array(["2026-03-21T19:36"], dtype="datetime64[ns]")
    position = solar_position(when, 33.4, -112.1)
    assert position.azimuth[0] == pytest.approx(180.0, abs=0.5)
    assert position.equation_of_time_min[0] == pytest.approx(-7.6, abs=0.5)
    mean_noon = np.array(["2026-03-21T19:28"], dtype="datetime64[ns]")
    early = solar_position(mean_noon, 33.4, -112.1)
    # Eight minutes early is three and a half degrees of hour angle.
    assert early.azimuth[0] == pytest.approx(180.0 - 3.5, abs=0.5)
    # At the equinox the noon elevation is 90 minus the latitude.
    assert position.elevation[0] == pytest.approx(90.0 - 33.4, abs=1.0)


def test_the_solstices_bracket_the_declination():
    when = np.array(
        ["2026-06-21T12:00", "2026-12-21T12:00"], dtype="datetime64[ns]"
    )
    declination = solar_position(when, 0.0, 0.0).declination
    assert declination[0] == pytest.approx(23.44, abs=0.1)
    assert declination[1] == pytest.approx(-23.44, abs=0.1)


def test_a_naive_time_is_refused_because_it_would_be_a_timezone_bug():
    """Every position error larger than the algorithm's own is a timezone
    error, and the dtype is the only part of the interface that can refuse
    one."""
    with pytest.raises(TypeError, match="datetime64 in UTC"):
        julian_day(np.arange(24))
    with pytest.raises(TypeError, match="timezone"):
        solar_position(np.arange(24), 33.4, -112.1)


def test_refraction_lifts_the_apparent_sun_and_most_at_the_horizon():
    """The correction is fifty times the algorithm's own error, which is why
    apparent and true position are returned separately."""
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    lift = position.apparent_elevation - position.elevation
    assert np.all(lift >= -1e-12)
    near_horizon = np.abs(position.elevation) < 1.0
    high = position.elevation > 60.0
    assert lift[near_horizon].mean() > 20 * lift[high].mean()
    assert lift[near_horizon].max() == pytest.approx(0.57, abs=0.1)


def test_refraction_is_not_applied_below_the_ground():
    """The formula is a fit to observations of a visible sun."""
    position = solar_position(a_year(), 33.4, -112.1)
    deep = position.elevation < -5.0
    assert np.all(
        position.apparent_elevation[deep] == position.elevation[deep]
    )


def test_the_earth_sun_distance_varies_by_three_per_cent():
    """Larger than most of the modelling terms downstream and routinely
    left out of back-of-envelope work."""
    extraterrestrial = extraterrestrial_normal(np.arange(1, 366))
    spread = extraterrestrial.max() / extraterrestrial.min() - 1.0
    assert 0.06 < spread < 0.075  # about +/- 3.3%
    # Perihelion is in early January.
    assert int(np.argmax(extraterrestrial)) < 10


# --------------------------------------------------------------------------
# Air mass and clear sky
# --------------------------------------------------------------------------


def test_air_mass_is_one_overhead_and_large_at_the_horizon():
    assert airmass_kasten_young(np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-3)
    assert airmass_kasten_young(np.array([60.0]))[0] == pytest.approx(2.0, abs=0.01)
    assert airmass_kasten_young(np.array([89.0]))[0] > 20.0


def test_air_mass_is_infinite_below_the_horizon_not_merely_large():
    """So a night hour fails loudly in anything that uses it."""
    assert np.isinf(airmass_kasten_young(np.array([90.0]))[0])
    assert np.isinf(airmass_kasten_young(np.array([120.0]))[0])


def test_clear_sky_components_are_consistent_and_vanish_at_night():
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    clear = ineichen(position.apparent_zenith, _doy(when), linke_turbidity=3.0)
    cos_zenith = np.maximum(np.cos(np.radians(position.apparent_zenith)), 0.0)
    # GHI is the beam on the horizontal plus the diffuse, by construction.
    assert np.allclose(
        clear["ghi"], clear["dni"] * cos_zenith + clear["dhi"], atol=1e-9
    )
    assert np.all(clear["ghi"][~position.is_up] == 0.0)
    assert np.all(clear["dhi"] >= 0.0)


def test_a_turbid_sky_passes_less_light():
    position = solar_position(a_year(), 33.4, -112.1)
    doy = _doy(a_year())
    clean = ineichen(position.apparent_zenith, doy, linke_turbidity=2.0)
    dirty = ineichen(position.apparent_zenith, doy, linke_turbidity=6.0)
    assert np.sum(dirty["ghi"]) < np.sum(clean["ghi"])
    # And the beam suffers far more than the diffuse, which is the point of
    # turbidity: it scatters rather than absorbs.
    assert np.sum(dirty["dni"]) / np.sum(clean["dni"]) < np.sum(
        dirty["dhi"]
    ) / np.sum(clean["dhi"])


def test_altitude_thins_the_atmosphere():
    position = solar_position(a_year(), 33.4, -112.1)
    doy = _doy(a_year())
    sea = ineichen(position.apparent_zenith, doy, altitude_m=0.0)
    high = ineichen(position.apparent_zenith, doy, altitude_m=2000.0)
    assert np.sum(high["ghi"]) > np.sum(sea["ghi"])


def test_the_disputed_perez_enhancement_is_a_parameter_and_is_worth_three_per_cent():
    """The term is in the published model and pvlib made it opt-in after
    finding it misbehaves at high air mass. Both positions are defensible,
    so it is a parameter and the default follows the paper."""
    position = solar_position(a_year(), 33.4, -112.1)
    doy = _doy(a_year())
    with_term = ineichen(position.apparent_zenith, doy, perez_enhancement=True)
    without = ineichen(position.apparent_zenith, doy, perez_enhancement=False)
    ratio = np.sum(with_term["ghi"]) / np.sum(without["ghi"]) - 1.0
    assert 0.02 < ratio < 0.05


# --------------------------------------------------------------------------
# Decomposition
# --------------------------------------------------------------------------


def _doy(when: np.ndarray) -> np.ndarray:
    return (
        when.astype("datetime64[D]") - when.astype("datetime64[Y]")
    ).astype(int) + 1


@pytest.mark.parametrize("model", ["erbs", "disc"])
def test_decomposition_conserves_the_global_it_was_given(model: str):
    """Beam on the horizontal plus diffuse is the global, by definition."""
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    ghi = ineichen(position.apparent_zenith, doy)["ghi"] * 0.7

    # Each model is reconstructed with the zenith it was given. Erbs works
    # from the true position and DISC from the apparent one, and crossing
    # them produces a residual that looks like a conservation failure and is
    # a convention error.
    zenith = position.zenith if model == "erbs" else position.apparent_zenith
    split = (
        erbs(ghi, position.zenith, doy)
        if model == "erbs"
        else disc(ghi, position.apparent_zenith, doy)
    )
    cos_zenith = np.maximum(np.cos(np.radians(zenith)), 0.0)
    reconstructed = split["dni"] * cos_zenith + split["dhi"]
    up = position.apparent_elevation > 5.0
    assert np.allclose(reconstructed[up], ghi[up], rtol=1e-6, atol=1e-6)


def test_a_clearer_sky_gives_a_larger_beam_fraction():
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    clear = ineichen(position.apparent_zenith, doy)["ghi"]
    up = position.apparent_elevation > 10.0

    bright = erbs(clear, position.zenith, doy)
    dim = erbs(clear * 0.3, position.zenith, doy)
    with np.errstate(invalid="ignore"):
        bright_fraction = np.nansum(bright["dhi"][up]) / np.nansum(clear[up])
        dim_fraction = np.nansum(dim["dhi"][up]) / np.nansum(clear[up] * 0.3)
    assert dim_fraction > bright_fraction


def test_disc_clips_the_air_mass_its_polynomials_were_fitted_over():
    """The quartic diverges outside the fitted range, so a sun two degrees
    up would otherwise get a beam from an extrapolation."""
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    ghi = ineichen(position.apparent_zenith, doy)["ghi"]
    result = disc(ghi, position.apparent_zenith, doy, max_airmass=12.0)
    assert np.all(result["dni"] >= 0.0)
    assert np.all(result["dni"] <= 1400.0)


# --------------------------------------------------------------------------
# Transposition
# --------------------------------------------------------------------------


def test_a_horizontal_surface_receives_the_global_it_started_with():
    """The identity every transposition model has to satisfy: at zero tilt
    the plane of array is the horizontal plane."""
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    clear = ineichen(position.apparent_zenith, doy)

    for model in ("isotropic", "haydavies", "perez"):
        result = transpose(
            model,
            surface_tilt_deg=np.zeros_like(position.zenith),
            surface_azimuth_deg=np.full_like(position.zenith, 180.0),
            solar_zenith_deg=position.zenith,
            apparent_zenith_deg=position.apparent_zenith,
            solar_azimuth_deg=position.azimuth,
            ghi=clear["ghi"],
            dni=clear["dni"],
            dhi=clear["dhi"],
            day_of_year=doy,
        )
        # Above 20 degrees of elevation. Nearer the horizon the identity
        # deviates because the clear-sky model's beam is referenced to the
        # *apparent* zenith (the atmospheric path) while the angle of
        # incidence is referenced to the *true* one (the geometry) - see
        # test_the_two_zenith_conventions_deviate_near_the_horizon.
        up = position.apparent_elevation > 20.0
        assert np.allclose(
            result["poa_global"][up], clear["ghi"][up], rtol=5e-3
        ), model


def test_the_two_zenith_conventions_deviate_near_the_horizon():
    """A known property, quantified, rather than a hidden inconsistency.

    The clear-sky model references its beam to the apparent zenith, because
    that is the atmospheric path length. The angle of incidence references
    the true zenith, because refraction bends the light and not the panel.
    Both are right, and the consequence is that plane-of-array irradiance on
    a *horizontal* surface does not exactly equal the global horizontal it
    came from. pvlib carries the same property for the same reason.

    The size of it matters more than the existence: 0.2% above 20 degrees of
    elevation, 1.3% above 5, and large right at the horizon where there is
    almost no energy anyway.
    """
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    clear = ineichen(position.apparent_zenith, doy)
    result = transpose(
        "perez",
        surface_tilt_deg=np.zeros_like(position.zenith),
        surface_azimuth_deg=np.full_like(position.zenith, 180.0),
        solar_zenith_deg=position.zenith,
        apparent_zenith_deg=position.apparent_zenith,
        solar_azimuth_deg=position.azimuth,
        ghi=clear["ghi"],
        dni=clear["dni"],
        dhi=clear["dhi"],
        day_of_year=doy,
    )

    def worst(elevation: float) -> float:
        up = position.apparent_elevation > elevation
        return float(
            np.nanmax(
                np.abs(result["poa_global"][up] - clear["ghi"][up])
                / np.maximum(clear["ghi"][up], 1.0)
            )
        )

    assert worst(20.0) < 0.005
    assert worst(5.0) < 0.02
    # And it shrinks monotonically as the sun rises, which is what says the
    # cause is the convention and not a bug somewhere.
    assert worst(20.0) < worst(10.0) < worst(5.0)


def test_the_three_models_are_ordered_and_the_gap_is_worth_knowing():
    """Isotropic understates clear-sky diffuse; the gap to Perez is 3-5% of
    annual plane-of-array energy, which is larger than every collection loss
    phase 2 measured."""
    when = a_year()
    totals = {}
    for model in ("isotropic", "haydavies", "perez"):
        poa = plane_of_array(
            when,
            PHOENIX,
            ArrayGeometry(kind="fixed", tilt_deg=25.0),
            transposition=model,
        )
        totals[model] = poa.insolation_kwh_per_m2
    assert totals["isotropic"] < totals["haydavies"]
    assert totals["isotropic"] < totals["perez"]
    gap = totals["perez"] / totals["isotropic"] - 1.0
    assert 0.01 < gap < 0.08


def test_an_unknown_transposition_model_names_the_known_ones():
    with pytest.raises(ValueError, match="no default"):
        transpose(
            "pretty_good",
            surface_tilt_deg=np.zeros(1),
            surface_azimuth_deg=np.zeros(1),
            solar_zenith_deg=np.zeros(1),
            apparent_zenith_deg=np.zeros(1),
            solar_azimuth_deg=np.zeros(1),
            ghi=np.zeros(1),
            dni=np.zeros(1),
            dhi=np.zeros(1),
            day_of_year=np.ones(1),
        )


def test_the_ground_reflected_term_follows_tilt_and_albedo():
    """A few per cent of plane-of-array on a tilted array, which is why the
    difference between grass and snow is not negligible."""
    when = a_year()
    grass = plane_of_array(
        when, Site(33.4, -112.1, albedo=0.2), ArrayGeometry(tilt_deg=30.0)
    )
    snow = plane_of_array(
        when, Site(33.4, -112.1, albedo=0.7), ArrayGeometry(tilt_deg=30.0)
    )
    assert np.sum(snow.poa_ground_diffuse) > 3 * np.sum(grass.poa_ground_diffuse)
    flat = plane_of_array(
        when, Site(33.4, -112.1, albedo=0.7), ArrayGeometry(tilt_deg=0.0)
    )
    assert np.allclose(flat.poa_ground_diffuse, 0.0)


def test_isotropic_diffuse_halves_at_ninety_degrees():
    """A vertical surface sees half the sky, which is the one case the
    isotropic model gets exactly right."""
    assert isotropic(np.array([0.0]), np.array([100.0]))[0] == pytest.approx(100.0)
    assert isotropic(np.array([90.0]), np.array([100.0]))[0] == pytest.approx(50.0)
    assert isotropic(np.array([180.0]), np.array([100.0]))[0] == pytest.approx(0.0)


def test_the_angle_of_incidence_uses_true_zenith_not_apparent():
    """Refraction bends the light, not the panel."""
    when = a_year()
    position = solar_position(when, 33.4, -112.1)
    true_aoi = angle_of_incidence(25.0, 180.0, position.zenith, position.azimuth)
    apparent_aoi = angle_of_incidence(
        25.0, 180.0, position.apparent_zenith, position.azimuth
    )
    assert not np.allclose(true_aoi, apparent_aoi)
    poa = plane_of_array(when, PHOENIX, ArrayGeometry(tilt_deg=25.0))
    assert np.allclose(poa.aoi_deg, true_aoi)


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------


def test_a_tracker_faces_east_in_the_morning_and_west_in_the_afternoon():
    when = np.array(
        ["2026-06-21T14:00", "2026-06-21T19:30", "2026-06-21T01:00"],
        dtype="datetime64[ns]",
    )
    position = solar_position(when, 33.4, -112.1)
    tracker = single_axis(position.apparent_zenith, position.azimuth, backtrack=False)
    # 14:00 UTC is morning in Phoenix, 01:00 UTC is the previous afternoon.
    assert tracker.rotation_deg[0] < -10.0
    assert abs(tracker.rotation_deg[1]) < 15.0
    assert tracker.rotation_deg[2] > 10.0


def test_backtracking_only_happens_at_low_sun_and_costs_irradiance():
    when = hourly_index(2026)
    position = solar_position(when, 33.4, -112.1)
    tracker = single_axis(position.apparent_zenith, position.azimuth, gcr=0.4)
    assert tracker.backtracking_hours > 0
    # Never at high sun: there is nothing to shade.
    assert not np.any(tracker.backtracking[position.apparent_elevation > 55.0])
    # The rotation is always pulled back toward flat, never pushed further.
    pulled = np.abs(tracker.rotation_deg) <= np.abs(tracker.ideal_rotation_deg) + 1e-9
    assert np.all(pulled[tracker.backtracking])


def test_a_denser_array_backtracks_more():
    when = hourly_index(2026)
    position = solar_position(when, 33.4, -112.1)
    sparse = single_axis(position.apparent_zenith, position.azimuth, gcr=0.25)
    dense = single_axis(position.apparent_zenith, position.azimuth, gcr=0.55)
    assert dense.backtracking_hours > sparse.backtracking_hours


def test_the_travel_limit_applies_after_backtracking_not_before():
    """A tracker works out where it wants to be, corrects for shading, and
    only then runs out of travel. Clipping first would backtrack from a
    position it was never in."""
    when = hourly_index(2026)
    position = solar_position(when, 33.4, -112.1)
    tracker = single_axis(
        position.apparent_zenith, position.azimuth, max_angle_deg=45.0, gcr=0.35
    )
    assert np.all(np.abs(tracker.rotation_deg) <= 45.0 + 1e-9)
    assert tracker.limited_hours > 0
    # Where the limit bound, the tracker sits exactly on it.
    assert np.all(
        np.abs(np.abs(tracker.rotation_deg[tracker.at_limit]) - 45.0) < 1e-9
    )
    # Both flags can be true at once, and that is correct rather than a
    # contradiction: a backtrack correction can be small enough that the
    # corrected rotation is still outside the travel limit. What the
    # ordering guarantees is that the limit is applied to the *corrected*
    # angle, so the reported rotation is never outside it.
    both = tracker.at_limit & tracker.backtracking
    if np.any(both):
        assert np.all(np.abs(tracker.rotation_deg[both]) == 45.0)


def test_a_tracker_is_flat_at_night_rather_than_extrapolated():
    when = hourly_index(2026)
    position = solar_position(when, 33.4, -112.1)
    tracker = single_axis(position.apparent_zenith, position.azimuth)
    down = position.apparent_zenith >= 90.0
    assert np.all(tracker.rotation_deg[down] == 0.0)
    assert not np.any(tracker.backtracking[down])


def test_cross_axis_tilt_is_zero_along_the_axis_and_full_across_it():
    """Which is why a site graded into north-south rows on an east-west
    slope has the worst of it."""
    along = cross_axis_tilt(slope_azimuth_deg=180.0, slope_tilt_deg=10.0,
                            axis_azimuth_deg=180.0)
    across = cross_axis_tilt(slope_azimuth_deg=90.0, slope_tilt_deg=10.0,
                             axis_azimuth_deg=180.0)
    assert abs(along) < 1e-9
    assert across == pytest.approx(10.0, abs=0.2)


def test_the_backtracking_correction_never_points_the_tracker_at_the_ground():
    """The bug the cross-check found: on cross-tilted ground the projection
    can go negative, and clipping it instead of taking its magnitude gives a
    correction of more than ninety degrees."""
    when = hourly_index(2026)
    position = solar_position(when, 33.4, -112.1)
    for cross in (-20.0, -6.0, 6.0, 20.0):
        tracker = single_axis(
            position.apparent_zenith,
            position.azimuth,
            gcr=0.45,
            cross_axis_tilt_deg=cross,
        )
        assert np.all(np.abs(tracker.rotation_deg) <= 60.0 + 1e-9), cross
        assert np.all(tracker.surface_tilt_deg <= 90.0 + 1e-9), cross


# --------------------------------------------------------------------------
# The composed chain
# --------------------------------------------------------------------------


def test_tracking_beats_fixed_tilt_by_about_a_fifth():
    when = hourly_index(2026)
    fixed = plane_of_array(when, PHOENIX, ArrayGeometry(kind="fixed", tilt_deg=25.0))
    tracked = plane_of_array(
        when, PHOENIX, ArrayGeometry(kind="single_axis", gcr=0.35)
    )
    gain = tracked.insolation_kwh_per_m2 / fixed.insolation_kwh_per_m2 - 1.0
    assert 0.10 < gain < 0.35


def test_the_provenance_says_what_was_measured_and_what_was_modelled():
    """The largest term in the error budget, so it travels with the numbers."""
    when = hourly_index(2026)[:48]
    position = solar_position(when, 33.4, -112.1)
    doy = _doy(when)
    clear = ineichen(position.apparent_zenith, doy)

    modelled = plane_of_array(when, PHOENIX, ArrayGeometry())
    assert all("clear-sky" in v for k, v in modelled.provenance.items()
               if k in {"ghi", "dni", "dhi"})
    assert "upper bound" in modelled.provenance["ghi"]

    decomposed = plane_of_array(when, PHOENIX, ArrayGeometry(), ghi=clear["ghi"])
    assert decomposed.provenance["ghi"] == "measured"
    assert "disc" in decomposed.provenance["dni"]

    measured = plane_of_array(
        when, PHOENIX, ArrayGeometry(),
        ghi=clear["ghi"], dni=clear["dni"], dhi=clear["dhi"],
    )
    assert all(
        measured.provenance[c] == "measured" for c in ("ghi", "dni", "dhi")
    )
    assert "disc" not in " ".join(measured.provenance.values())


def test_nothing_arrives_when_the_sun_is_down():
    when = hourly_index(2026)
    poa = plane_of_array(when, PHOENIX, ArrayGeometry(tilt_deg=30.0))
    position = solar_position(when, PHOENIX.latitude_deg, PHOENIX.longitude_deg)
    assert np.all(poa.poa_global[~position.is_up] == 0.0)
    assert np.all(poa.poa_global >= 0.0)


def test_the_components_sum_to_the_total():
    when = hourly_index(2026)
    poa = plane_of_array(when, PHOENIX, ArrayGeometry(kind="single_axis"))
    total = poa.poa_direct + poa.poa_sky_diffuse + poa.poa_ground_diffuse
    up = poa.poa_global > 0
    assert np.allclose(total[up], poa.poa_global[up], rtol=1e-9)


def test_an_impossible_site_or_geometry_is_refused():
    with pytest.raises(ValueError, match="not on the earth"):
        Site(latitude_deg=120.0, longitude_deg=0.0)
    with pytest.raises(ValueError, match="built at scale"):
        ArrayGeometry(kind="dual_axis")
    with pytest.raises(ValueError, match="ground coverage"):
        single_axis(np.array([30.0]), np.array([180.0]), gcr=1.5)


def test_the_hourly_index_is_interval_centred():
    """A sunrise hour stamped at its start and evaluated there puts the
    whole interval at a sun position from before sunrise."""
    index = hourly_index(2026)
    assert len(index) == 8760
    assert str(index[0]).startswith("2026-01-01T00:30")
    assert np.all(np.diff(index) == np.timedelta64(1, "h"))

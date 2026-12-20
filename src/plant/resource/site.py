"""A site, an array geometry, and the plane-of-array irradiance between them.

The entry point that closes the chain. Before this module the energy model
took plane-of-array irradiance as an input and nothing produced it, so the
package could model a plant but not site one. :func:`plane_of_array` is what
turns a latitude, a date range and whatever measurements exist into the
numbers :mod:`plant.electrical` runs on.

**Measurement first, model as fallback, and it tells you which it used.** The
decomposition correlations have 10-20% scatter on an hourly value, so the
difference between a site with measured DNI and one without is larger than
every modelling choice downstream. The signature reflects that: pass whatever
you have and the function fills the rest, recording the provenance of each
component on the result. A function that silently modelled what it could have
measured would be hiding the largest term in its own error budget.

**The two array geometries are the two that exist at scale.** Fixed tilt and
single-axis tracking. Dual-axis is in the SKU database and is not here,
because the geometry is only worth writing once there is a concentrating
technology to use it — and the 5-10% of annual energy it gains over single
axis does not pay for its cost on a flat-plate array, which is why nobody
builds it.

What this does not do: horizon shading from terrain, row-to-row shading
*geometry* (backtracking avoids it; the residual after backtracking is not
modelled), spectral correction, or bifacial rear-side gain. Each is named in
``docs/ROADMAP.md`` with what it is worth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from plant.resource.irradiance import (
    angle_of_incidence,
    disc,
    erbs,
    ineichen,
    transpose,
)
from plant.resource.solarposition import solar_position
from plant.resource.tracking import single_axis

__all__ = ["Site", "ArrayGeometry", "PlaneOfArray", "plane_of_array", "hourly_index"]


@dataclass(frozen=True)
class Site:
    """Where the plant is and what the air above it is like.

    Parameters
    ----------
    linke_turbidity:
        The clear-sky model's only free parameter and the carrier of most of
        its uncertainty. 2 for a high desert, 3-4 temperate, 6+ humid or
        industrial. Only used when no measurement is supplied.
    albedo:
        Ground reflectance. 0.2 for grass and soil, 0.25-0.35 for desert
        caliche, 0.6+ for snow — and on a tilted array the ground-reflected
        term is a few per cent of plane-of-array irradiance, so the
        difference between grass and snow is not negligible.
    """

    latitude_deg: float
    longitude_deg: float
    altitude_m: float = 0.0
    albedo: float = 0.2
    linke_turbidity: float = 3.0
    temperature_c: float = 12.0
    name: str = ""

    def __post_init__(self) -> None:
        if not -90.0 <= self.latitude_deg <= 90.0:
            raise ValueError(f"latitude {self.latitude_deg} is not on the earth")
        if not -180.0 <= self.longitude_deg <= 360.0:
            raise ValueError(f"longitude {self.longitude_deg} is out of range")

    @property
    def pressure_pa(self) -> float:
        """Barometric pressure at the site altitude, for air mass."""
        return 101325.0 * (1.0 - 2.25577e-5 * self.altitude_m) ** 5.25588


@dataclass(frozen=True)
class ArrayGeometry:
    """How the modules are mounted and, if they move, how.

    Parameters
    ----------
    kind:
        ``"fixed"`` or ``"single_axis"``.
    tilt_deg, azimuth_deg:
        Fixed-tilt only. A tilt near the latitude maximises annual energy;
        utility-scale plants sit below that to cut racking cost and land.
    gcr:
        Single-axis only, and the single largest layout decision: it sets
        both the land needed and how much the tracker has to backtrack.
    cross_axis_tilt_deg:
        From :func:`plant.resource.tracking.cross_axis_tilt`. Leaving it at
        zero on sloped ground makes the backtracking solve a geometry the
        site does not have.
    backtrack:
        **Turning this off raises the reported irradiance and lowers the
        real energy**, which is a trap worth stating plainly. Without
        backtracking the modules face the sun more directly at low sun, so
        plane-of-array irradiance goes *up* — by about 5% of the annual
        total at a ground coverage ratio of 0.35. What it does not do is
        model the row-to-row shading that backtracking exists to avoid,
        which on a dense array costs far more than the 5% it gained.

        So ``backtrack=False`` is for reproducing a model that ignored
        shading, not for evaluating a plant that does. Comparing the two
        settings as if the higher number were better is the specific error
        this note exists to prevent, and nothing in the irradiance chain can
        catch it — the shading loss is a geometry calculation that lives
        with the array layout, which is not in this package yet.
    """

    kind: Literal["fixed", "single_axis"] = "fixed"
    tilt_deg: float = 25.0
    azimuth_deg: float = 180.0
    axis_tilt_deg: float = 0.0
    axis_azimuth_deg: float = 180.0
    max_angle_deg: float = 60.0
    backtrack: bool = True
    gcr: float = 0.35
    cross_axis_tilt_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"fixed", "single_axis"}:
            raise ValueError(
                f"unknown geometry {self.kind!r}; this module implements 'fixed' "
                "and 'single_axis', which are the two built at scale"
            )


@dataclass(frozen=True)
class PlaneOfArray:
    """Irradiance in the plane of the array, and where each part came from.

    Parameters
    ----------
    poa_global, poa_direct, poa_sky_diffuse, poa_ground_diffuse:
        The total and its three components. Kept separate because the
        incidence angle modifier applies to the beam alone, and applying it
        to the total is a mistake worth a per cent of annual energy.
    provenance:
        Which of GHI, DNI and DHI were measured and which were modelled, and
        by what. The largest term in the error budget, so it travels with
        the numbers rather than in a comment.
    """

    poa_global: np.ndarray
    poa_direct: np.ndarray
    poa_sky_diffuse: np.ndarray
    poa_ground_diffuse: np.ndarray
    aoi_deg: np.ndarray
    surface_tilt_deg: np.ndarray
    surface_azimuth_deg: np.ndarray
    solar_zenith_deg: np.ndarray
    solar_azimuth_deg: np.ndarray
    ghi: np.ndarray
    dni: np.ndarray
    dhi: np.ndarray
    provenance: dict[str, str]
    tracker_backtracking: np.ndarray | None = None
    tracker_at_limit: np.ndarray | None = None

    def __len__(self) -> int:
        return int(np.size(self.poa_global))

    @property
    def insolation_kwh_per_m2(self) -> float:
        """Annual plane-of-array insolation, assuming hourly intervals."""
        return float(np.sum(self.poa_global)) / 1000.0

    def describe(self) -> str:
        lines = [
            f"plane of array: {len(self):,} intervals, "
            f"{self.insolation_kwh_per_m2:,.0f} kWh/m2, peak "
            f"{float(np.max(self.poa_global)):,.0f} W/m2",
        ]
        for component, source in sorted(self.provenance.items()):
            lines.append(f"  {component}: {source}")
        if self.tracker_backtracking is not None:
            lines.append(
                f"  tracker: {int(np.sum(self.tracker_backtracking)):,} intervals "
                f"backtracking, {int(np.sum(self.tracker_at_limit)):,} at the "
                "travel limit"
            )
        return "\n".join(lines)


def hourly_index(year: int, *, interval_minutes: int = 60) -> np.ndarray:
    """A UTC ``datetime64`` index for one year, interval-centred.

    Centred rather than interval-beginning, because an irradiance value
    stamped at the start of an hour and evaluated there puts the whole of a
    sunrise hour at the sun's position before sunrise. The half-interval
    offset is worth a few per cent of energy in the first and last hour of
    each day and nothing at all in the middle.
    """
    start = np.datetime64(f"{year}-01-01T00:00", "m")
    end = np.datetime64(f"{year + 1}-01-01T00:00", "m")
    steps = int((end - start) / np.timedelta64(interval_minutes, "m"))
    offsets = (np.arange(steps) * interval_minutes + interval_minutes / 2).astype(
        "timedelta64[m]"
    )
    return (start + offsets).astype("datetime64[ns]")


def plane_of_array(
    when: np.ndarray,
    site: Site,
    geometry: ArrayGeometry,
    *,
    ghi: np.ndarray | None = None,
    dni: np.ndarray | None = None,
    dhi: np.ndarray | None = None,
    decomposition: Literal["disc", "erbs"] = "disc",
    transposition: Literal["perez", "haydavies", "isotropic"] = "perez",
    perez_enhancement: bool = True,
) -> PlaneOfArray:
    """Plane-of-array irradiance from whatever measurements exist.

    Parameters
    ----------
    when:
        UTC ``datetime64``. See :func:`hourly_index`.
    ghi, dni, dhi:
        Whatever is measured. All three given are used as-is; ``ghi`` alone
        is decomposed; none at all falls back to the clear-sky model, which
        produces an upper bound and is labelled as one.
    decomposition:
        ``"disc"`` is quasi-physical and behaves better at high air mass;
        ``"erbs"`` is the older correlation and is kept because a great deal
        of published work used it.
    transposition:
        ``"perez"`` is the reference, ``"isotropic"`` is what older work
        used, and the gap between them is 3-5% of annual plane-of-array
        energy.

    Notes
    -----
    Three provenance cases, and the third is the one to be careful with. A
    clear-sky fallback is not a weather year: it has no clouds, so annual
    energy is far too high and the hours at high loading are far too many.
    It is useful for a geometry comparison, where both cases share the
    error, and misleading for an energy yield.
    """
    position = solar_position(
        when,
        site.latitude_deg,
        site.longitude_deg,
        pressure_pa=site.pressure_pa,
        temperature_c=site.temperature_c,
    )
    day_of_year = (
        (when.astype("datetime64[D]") - when.astype("datetime64[Y]")).astype(int) + 1
    )

    provenance: dict[str, str] = {}
    if ghi is not None and dni is not None and dhi is not None:
        ghi_a, dni_a, dhi_a = (np.asarray(x, dtype=float) for x in (ghi, dni, dhi))
        provenance = {c: "measured" for c in ("ghi", "dni", "dhi")}
    elif ghi is not None:
        ghi_a = np.asarray(ghi, dtype=float)
        split = (
            disc(ghi_a, position.apparent_zenith, day_of_year,
                 pressure_pa=site.pressure_pa)
            if decomposition == "disc"
            else erbs(ghi_a, position.zenith, day_of_year)
        )
        dni_a, dhi_a = split["dni"], split["dhi"]
        provenance = {
            "ghi": "measured",
            "dni": f"modelled by {decomposition}",
            "dhi": f"modelled by {decomposition}",
        }
    else:
        clear = ineichen(
            position.apparent_zenith,
            day_of_year,
            linke_turbidity=site.linke_turbidity,
            altitude_m=site.altitude_m,
            pressure_pa=site.pressure_pa,
            perez_enhancement=perez_enhancement,
        )
        ghi_a, dni_a, dhi_a = clear["ghi"], clear["dni"], clear["dhi"]
        provenance = {
            c: (
                f"clear-sky (Ineichen, Linke {site.linke_turbidity:g}) — "
                "an upper bound, not a weather year"
            )
            for c in ("ghi", "dni", "dhi")
        }

    backtracking = at_limit = None
    if geometry.kind == "single_axis":
        tracker = single_axis(
            position.apparent_zenith,
            position.azimuth,
            axis_tilt_deg=geometry.axis_tilt_deg,
            axis_azimuth_deg=geometry.axis_azimuth_deg,
            max_angle_deg=geometry.max_angle_deg,
            backtrack=geometry.backtrack,
            gcr=geometry.gcr,
            cross_axis_tilt_deg=geometry.cross_axis_tilt_deg,
        )
        surface_tilt = tracker.surface_tilt_deg
        surface_azimuth = tracker.surface_azimuth_deg
        backtracking = tracker.backtracking
        at_limit = tracker.at_limit
        provenance["geometry"] = (
            f"single-axis, GCR {geometry.gcr:g}, "
            f"{'backtracking' if geometry.backtrack else 'no backtracking'}"
        )
    else:
        shape = np.shape(position.zenith)
        surface_tilt = np.full(shape, float(geometry.tilt_deg))
        surface_azimuth = np.full(shape, float(geometry.azimuth_deg))
        provenance["geometry"] = (
            f"fixed tilt {geometry.tilt_deg:g} deg at {geometry.azimuth_deg:g} deg"
        )

    result = transpose(
        transposition,
        surface_tilt_deg=surface_tilt,
        surface_azimuth_deg=surface_azimuth,
        solar_zenith_deg=position.zenith,
        apparent_zenith_deg=position.apparent_zenith,
        solar_azimuth_deg=position.azimuth,
        ghi=ghi_a,
        dni=dni_a,
        dhi=dhi_a,
        day_of_year=day_of_year,
        albedo=site.albedo,
    )
    provenance["transposition"] = transposition

    # Nothing arrives when the sun is down. Stated rather than left to the
    # geometry, because a transposition model fed a below-horizon sun
    # returns a small positive ground-reflected term from a GHI of zero.
    down = ~position.is_up
    poa_global = np.where(down, 0.0, result["poa_global"])

    return PlaneOfArray(
        poa_global=poa_global,
        poa_direct=np.where(down, 0.0, result["poa_direct"]),
        poa_sky_diffuse=np.where(down, 0.0, result["poa_sky_diffuse"]),
        poa_ground_diffuse=np.where(down, 0.0, result["poa_ground_diffuse"]),
        aoi_deg=angle_of_incidence(
            surface_tilt, surface_azimuth, position.zenith, position.azimuth
        ),
        surface_tilt_deg=surface_tilt,
        surface_azimuth_deg=surface_azimuth,
        solar_zenith_deg=position.zenith,
        solar_azimuth_deg=position.azimuth,
        ghi=ghi_a,
        dni=dni_a,
        dhi=dhi_a,
        provenance=provenance,
        tracker_backtracking=backtracking,
        tracker_at_limit=at_limit,
    )

"""Single-axis tracking, and the backtracking that stops rows shading each other.

A tracker turns to face the sun, except when it cannot — and the exception is
most of what matters. At low sun a row that faced the sun directly would throw
its shadow across the row behind it, so the controller deliberately rotates
*away* from the sun to keep the rows in each other's light. That is
backtracking, and on a dense array it is worth far more than every collection
loss in :mod:`plant.electrical` put together.

**Three geometry terms, in descending order of how often they are forgotten:**

1. **Backtracking**, set by the ground coverage ratio. Without it a GCR of
   0.4 array shades itself for the first and last hour of every day.
2. **Cross-axis tilt**, the slope of the ground *perpendicular* to the
   tracker axis. It changes the geometry backtracking has to solve, because
   on a side slope the rows are no longer at the same height. Routinely
   taken as zero, and on rolling terrain it is not.
3. **Axis tilt**, the slope *along* the axis. Small on most sites and
   included because the formulation costs nothing once the rotation is
   written as a vector problem.

**The rotation limit is applied last, and that ordering is the model.** A
tracker computes where it wants to be, corrects for backtracking, and *then*
discovers it has run out of travel. Clipping before backtracking would
produce a tracker that backtracks from a position it was never in.

Checked against ``pvlib.tracking.singleaxis`` in
``benchmarks/pvlib_crosscheck.py``, which is the only sensible way to validate
a geometry calculation of this shape: the formulae are short and the sign
conventions are a minefield.

References
----------
Marion, W. F., Dobos, A. P. (2013). *Rotation Angle for the Optimum Tracking
of One-Axis Trackers*. NREL/TP-6A20-58891.

Anderson, K., Mikofski, M. (2020). *Slope-Aware Backtracking for Single-Axis
Trackers*. NREL/TP-5K00-76626 — the cross-axis tilt term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TrackerPosition", "single_axis", "cross_axis_tilt", "ideal_rotation"]


@dataclass(frozen=True)
class TrackerPosition:
    """Where the tracker is pointing, and whether it got there.

    Parameters
    ----------
    rotation_deg:
        Rotation from horizontal about the tracker axis, after backtracking
        and after the travel limit. Positive is toward the axis's "east".
    surface_tilt_deg, surface_azimuth_deg:
        The plane the modules present, which is what the transposition model
        needs. Derived from the rotation rather than carried independently,
        so the two cannot disagree.
    backtracking:
        Where the controller rotated away from the sun to avoid shading the
        next row. Reported so a study can count the hours and see what the
        ground coverage ratio is costing.
    at_limit:
        Where the travel limit bound. A tracker spending many hours here is
        one whose rotation limit, not its tracking, is setting its output.
    """

    rotation_deg: np.ndarray
    surface_tilt_deg: np.ndarray
    surface_azimuth_deg: np.ndarray
    backtracking: np.ndarray
    at_limit: np.ndarray
    ideal_rotation_deg: np.ndarray

    @property
    def backtracking_hours(self) -> int:
        return int(np.sum(self.backtracking))

    @property
    def limited_hours(self) -> int:
        return int(np.sum(self.at_limit))


def cross_axis_tilt(
    slope_azimuth_deg: float, slope_tilt_deg: float, axis_azimuth_deg: float
) -> float:
    """Ground slope perpendicular to the tracker axis, in degrees.

    The term that makes backtracking on sloped ground different from
    backtracking on flat ground: rows on a side slope sit at different
    heights, so the shadow geometry is no longer symmetric about noon.
    Zero when the slope runs along the axis, which is why a site graded into
    north-south rows on an east-west slope has the worst of it.
    """
    slope_azimuth = np.radians(slope_azimuth_deg)
    slope_tilt = np.radians(slope_tilt_deg)
    axis_azimuth = np.radians(axis_azimuth_deg)
    return float(
        np.degrees(
            np.arctan(
                np.sin(slope_tilt)
                * np.sin(axis_azimuth - slope_azimuth)
                / np.cos(slope_tilt)
            )
        )
    )


def ideal_rotation(
    apparent_zenith_deg: np.ndarray,
    apparent_azimuth_deg: np.ndarray,
    *,
    axis_tilt_deg: float = 0.0,
    axis_azimuth_deg: float = 180.0,
) -> np.ndarray:
    """Rotation that would point the modules straight at the sun.

    Before backtracking and before the travel limit. Written as the
    projection of the sun vector onto the plane perpendicular to the axis,
    which is the formulation least likely to get a sign wrong.
    """
    zenith = np.radians(np.asarray(apparent_zenith_deg, dtype=float))
    azimuth = np.radians(np.asarray(apparent_azimuth_deg, dtype=float))
    axis_tilt = np.radians(axis_tilt_deg)
    axis_azimuth = np.radians(axis_azimuth_deg)

    relative = azimuth - axis_azimuth
    # Sun vector components in the tracker frame: across the axis, and along
    # the normal when the tracker is flat.
    across = np.sin(zenith) * np.sin(relative)
    normal = np.cos(zenith) * np.cos(axis_tilt) + np.sin(zenith) * np.cos(
        relative
    ) * np.sin(axis_tilt)
    return np.degrees(np.arctan2(across, normal))


def single_axis(
    apparent_zenith_deg: np.ndarray,
    apparent_azimuth_deg: np.ndarray,
    *,
    axis_tilt_deg: float = 0.0,
    axis_azimuth_deg: float = 180.0,
    max_angle_deg: float = 60.0,
    backtrack: bool = True,
    gcr: float = 0.35,
    cross_axis_tilt_deg: float = 0.0,
) -> TrackerPosition:
    """Solve a single-axis tracker's position over a time series.

    Parameters
    ----------
    axis_azimuth_deg:
        Compass direction the axis points. 180 is a north-south axis, which
        is what almost every utility-scale tracker uses; an east-west axis
        gives a flatter seasonal profile and less annual energy.
    max_angle_deg:
        Travel limit either side of horizontal. 60 is standard and 45 is a
        shorter, cheaper row that gives up morning and evening energy.
    gcr:
        Ground coverage ratio: module area over land area. The single
        largest layout decision on a tracker plant, and the only input
        backtracking depends on.
    cross_axis_tilt_deg:
        From :func:`cross_axis_tilt`. Leaving it at zero on sloped ground
        makes the backtracking solve the wrong geometry.

    Notes
    -----
    Where the sun is below the horizon the tracker is reported flat rather
    than at some extrapolated rotation. A night-time rotation is not
    meaningful and letting the arctangent produce one puts a surface tilt
    into the transposition model for hours with no sun, which is harmless
    until somebody averages it.
    """
    if not 0.0 < gcr <= 1.0:
        raise ValueError(f"ground coverage ratio {gcr} is not in (0, 1]")

    zenith = np.asarray(apparent_zenith_deg, dtype=float)
    ideal = ideal_rotation(
        zenith,
        apparent_azimuth_deg,
        axis_tilt_deg=axis_tilt_deg,
        axis_azimuth_deg=axis_azimuth_deg,
    )

    if backtrack:
        # How far apart the axes are, in units of row width, measured in the
        # plane the shadow actually falls in.
        axes_distance = 1.0 / (gcr * np.cos(np.radians(cross_axis_tilt_deg)))
        # The magnitude of the projection, not its signed value. On a
        # cross-tilted array the rotation can swing past the array plane, and
        # there the cosine goes negative — clipping it instead of taking the
        # magnitude produces a correction of more than ninety degrees and a
        # tracker pointed at the ground. (The same case pvlib fixed in its
        # issue 824; this model had the bug until the cross-check found it.)
        projection = np.abs(
            axes_distance * np.cos(np.radians(ideal - cross_axis_tilt_deg))
        )
        with np.errstate(invalid="ignore"):
            correction = np.degrees(
                -np.sign(ideal) * np.arccos(np.clip(projection, -1.0, 1.0))
            )
        # Applied only where the rows can actually shade each other. In the
        # middle of the day the projection exceeds one, there is nothing to
        # avoid, and the tracker simply faces the sun.
        shading = projection < 1.0
        rotation = ideal + np.where(shading, correction, 0.0)
        backtracking = shading & (np.abs(correction) > 1e-9)
    else:
        rotation = ideal.copy()
        backtracking = np.zeros(ideal.shape, dtype=bool)

    # The travel limit applies last: a tracker works out where it wants to
    # be, corrects for shading, and only then runs out of travel.
    limited = np.clip(rotation, -max_angle_deg, max_angle_deg)
    at_limit = np.abs(limited - rotation) > 1e-9
    rotation = limited

    # Where the sun is down, the tracker is flat and says so.
    down = zenith >= 90.0
    rotation = np.where(down, 0.0, rotation)
    backtracking = backtracking & ~down
    at_limit = at_limit & ~down

    # Surface orientation from the rotation, as the normal vector rotated
    # back out of the tracker frame.
    theta = np.radians(rotation)
    axis_tilt = np.radians(axis_tilt_deg)
    axis_azimuth = np.radians(axis_azimuth_deg)

    normal_up = np.cos(theta) * np.cos(axis_tilt)
    normal_east = np.sin(theta) * np.cos(axis_azimuth) + np.cos(theta) * np.sin(
        axis_tilt
    ) * np.sin(axis_azimuth)
    normal_north = -np.sin(theta) * np.sin(axis_azimuth) + np.cos(theta) * np.sin(
        axis_tilt
    ) * np.cos(axis_azimuth)

    surface_tilt = np.degrees(np.arccos(np.clip(normal_up, -1.0, 1.0)))
    surface_azimuth = np.mod(np.degrees(np.arctan2(normal_east, normal_north)), 360.0)

    return TrackerPosition(
        rotation_deg=rotation,
        surface_tilt_deg=surface_tilt,
        surface_azimuth_deg=surface_azimuth,
        backtracking=backtracking,
        at_limit=at_limit,
        ideal_rotation_deg=ideal,
    )

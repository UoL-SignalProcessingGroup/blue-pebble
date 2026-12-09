"""Ground truth for recorded data: resampling sparse tracks and projecting them onto an array.

:func:`resample_ground_truth_path` turns sparse reports (GPS fixes, radar plots) into a
path sampled at the times needed, and :func:`bearing_ground_truth_path` turns a path into
the bearings a BTR overlays. Tracks are ``[x, vx, y, vy, z, vz]``, ``x`` east, ``y``
north, ``z`` up.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray
from stonesoup.types.array import StateVector
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState

from ..platform.frames import math_azimuth_to_compass_deg

if TYPE_CHECKING:
    from ..arrays import PlatformState

FloatArray: TypeAlias = NDArray[np.floating[Any]]


class _ArrayGeometry(Protocol):
    """Anything that reports an array's geometry over time, such as a sensor array."""

    def get_platform_state_at(self, timestamp: datetime) -> "PlatformState | None":
        """Return the platform and array state at ``timestamp``, or None if unknown."""
        ...


def _array_centres(
    array: _ArrayGeometry, timestamps: Sequence[datetime]
) -> tuple[FloatArray, FloatArray]:
    """Return the mean sensor position ``(east_m, north_m)`` at each timestamp.

    Times the array has no state for are ``nan``.
    """
    east = np.full(len(timestamps), np.nan)
    north = np.full(len(timestamps), np.nan)
    for index, timestamp in enumerate(timestamps):
        state = array.get_platform_state_at(timestamp)
        if state is None:
            continue
        sensors = np.asarray(state.array.state_vector, dtype=np.float64)
        east[index] = float(np.mean(sensors[0]))
        north[index] = float(np.mean(sensors[1]))
    return east, north


def true_bearings_deg(
    array: _ArrayGeometry,
    path: GroundTruthPath,
    timestamps: Sequence[datetime],
) -> tuple[FloatArray, FloatArray]:
    """Compute the true bearing and range from an array to a ground-truth path.

    Bearings are from the array's mean sensor position. Outside the path's span, or where
    the array has no state, the result is ``nan`` rather than an extrapolation.

    Parameters
    ----------
    array : SensorArray
        The array, or anything else with ``get_platform_state_at``.
    path : GroundTruthPath
        Cartesian ground truth to measure to, with east and north at state-vector
        indices 0 and 2.
    timestamps : sequence of datetime
        Times to evaluate at.

    Returns
    -------
    tuple of numpy.ndarray
        ``(bearing_deg, range_m)``, with bearing in degrees clockwise from north.

    """
    timestamps = list(timestamps)
    if not timestamps or not path.states:
        empty = np.full(len(timestamps), np.nan)
        return empty, empty.copy()

    reference = timestamps[0]
    times_s = np.array([(time - reference).total_seconds() for time in timestamps])
    states = sorted(path.states, key=lambda state: state.timestamp)
    path_times_s = np.array([(state.timestamp - reference).total_seconds() for state in states])
    path_east = np.array([float(state.state_vector[0]) for state in states])
    path_north = np.array([float(state.state_vector[2]) for state in states])

    target_east = np.interp(times_s, path_times_s, path_east)
    target_north = np.interp(times_s, path_times_s, path_north)
    outside = (times_s < path_times_s[0]) | (times_s > path_times_s[-1])

    array_east, array_north = _array_centres(array, timestamps)
    delta_east = target_east - array_east
    delta_north = target_north - array_north
    bearing_deg = np.asarray(
        math_azimuth_to_compass_deg(np.arctan2(delta_north, delta_east)), dtype=np.float64
    )
    range_m = np.hypot(delta_east, delta_north)

    bearing_deg[outside] = np.nan
    range_m[outside] = np.nan
    return bearing_deg, range_m


def bearing_ground_truth_path(
    array: _ArrayGeometry,
    path: GroundTruthPath,
    timestamps: Sequence[datetime],
) -> GroundTruthPath:
    """Reduce a Cartesian ground-truth path to the bearing series a BTR overlays.

    Each state holds one azimuth in radians, as :func:`~bluepebble.plotter.plot_btr`
    expects. Samples where the truth is unknown are dropped, leaving a gap in the line.

    Parameters
    ----------
    array : SensorArray
        The array the bearings are measured from, or anything else with
        ``get_platform_state_at``.
    path : GroundTruthPath
        Cartesian ground truth, with east and north at state-vector indices 0 and 2.
    timestamps : sequence of datetime
        Times to evaluate at, normally the bearing-time record's.

    Returns
    -------
    GroundTruthPath
        One state per known sample, carrying the azimuth in radians anticlockwise
        from east, and the source path's metadata.

    """
    timestamps = list(timestamps)
    bearing_deg, _ = true_bearings_deg(array, path, timestamps)
    azimuth_rad = np.deg2rad(90.0 - bearing_deg)
    states = [
        GroundTruthState(state_vector=np.array([float(azimuth)]), timestamp=timestamp)
        for timestamp, azimuth in zip(timestamps, azimuth_rad, strict=True)
        if np.isfinite(azimuth)
    ]
    bearing_path = GroundTruthPath(states)
    if states:
        bearing_path.metadata.update(path.metadata)
    return bearing_path


def interpolate_ground_truth(
    path: GroundTruthPath,
    times_s: FloatArray,
    start_time: datetime,
    max_extrapolation_s: float = 0.0,
    aft_offset_m: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Interpolate a sparse path between its reports using their reported velocities.

    A cubic Hermite curve follows turns between reports; a segment whose velocities
    disagree with its displacement (a stale course or a fix glitch) is a straight line.

    Parameters
    ----------
    path : GroundTruthPath
        Sparse Cartesian path, ``[x, vx, y, vy, ...]``.
    times_s : numpy.ndarray
        Times to evaluate at, in seconds from ``start_time``.
    start_time : datetime
        Time corresponding to ``t = 0``.
    max_extrapolation_s : float, optional
        How far beyond the path's ends to dead-reckon, in seconds. Further out, the result
        is ``nan``. Default 0.
    aft_offset_m : float, optional
        Report the point this far behind the reported position, along the direction of
        travel, instead of the position itself. A towed source, or a ship's propellers,
        lie behind the GPS antenna that reports the position. Default 0.

    Returns
    -------
    tuple of numpy.ndarray
        ``(east_m, north_m, velocity_east_mps, velocity_north_mps)``.

    Raises
    ------
    ValueError
        If the path has no states.

    """
    states = sorted(path.states, key=lambda state: state.timestamp)
    if not states:
        raise ValueError("The path has no states to interpolate")
    knots = np.array([(state.timestamp - start_time).total_seconds() for state in states])
    east = np.array([float(state.state_vector[0]) for state in states])
    velocity_east = np.array([float(state.state_vector[1]) for state in states])
    north = np.array([float(state.state_vector[2]) for state in states])
    velocity_north = np.array([float(state.state_vector[3]) for state in states])

    query = np.asarray(times_s, dtype=np.float64)
    out_east = np.full(query.shape, np.nan)
    out_north = np.full(query.shape, np.nan)
    out_velocity_east = np.full(query.shape, np.nan)
    out_velocity_north = np.full(query.shape, np.nan)

    if knots.size > 1:
        segment = np.clip(np.searchsorted(knots, query, side="right") - 1, 0, knots.size - 2)
        step = np.maximum(knots[segment + 1] - knots[segment], 1e-9)
        phase = (query - knots[segment]) / step

        def hermite(position: FloatArray, velocity: FloatArray) -> tuple[FloatArray, FloatArray]:
            first = position[segment]
            last = position[segment + 1]
            first_slope = velocity[segment] * step
            last_slope = velocity[segment + 1] * step
            value = (
                (2 * phase**3 - 3 * phase**2 + 1) * first
                + (phase**3 - 2 * phase**2 + phase) * first_slope
                + (-2 * phase**3 + 3 * phase**2) * last
                + (phase**3 - phase**2) * last_slope
            )
            rate = (
                (6 * phase**2 - 6 * phase) * first
                + (3 * phase**2 - 4 * phase + 1) * first_slope
                + (-6 * phase**2 + 6 * phase) * last
                + (3 * phase**2 - 2 * phase) * last_slope
            ) / step
            return value, rate

        east_h, rate_east = hermite(east, velocity_east)
        north_h, rate_north = hermite(north, velocity_north)
        linear_east = np.interp(query, knots, east)
        linear_north = np.interp(query, knots, north)
        chord_east = (east[segment + 1] - east[segment]) / step
        chord_north = (north[segment + 1] - north[segment]) / step

        # A reasonable curve's end slopes roughly match its chord. Anything further out than
        # half the chord plus 20 m over the segment is not a turn the vessel made.
        mean_velocity_east = 0.5 * (velocity_east[segment] + velocity_east[segment + 1])
        mean_velocity_north = 0.5 * (velocity_north[segment] + velocity_north[segment + 1])
        mismatch_m = (
            np.hypot(mean_velocity_east - chord_east, mean_velocity_north - chord_north) * step
        )
        chord_m = np.hypot(chord_east, chord_north) * step
        inconsistent = mismatch_m > 0.5 * chord_m + 20.0

        inside = (query >= knots[0]) & (query <= knots[-1])
        out_east[inside] = np.where(inconsistent, linear_east, east_h)[inside]
        out_north[inside] = np.where(inconsistent, linear_north, north_h)[inside]
        out_velocity_east[inside] = np.where(inconsistent, chord_east, rate_east)[inside]
        out_velocity_north[inside] = np.where(inconsistent, chord_north, rate_north)[inside]
    else:
        at_knot = query == knots[0]
        out_east[at_knot] = east[0]
        out_north[at_knot] = north[0]
        out_velocity_east[at_knot] = velocity_east[0]
        out_velocity_north[at_knot] = velocity_north[0]

    for end, side in ((0, query < knots[0]), (-1, query > knots[-1])):
        reach = side & (np.abs(query - knots[end]) <= max_extrapolation_s)
        out_east[reach] = east[end] + velocity_east[end] * (query[reach] - knots[end])
        out_north[reach] = north[end] + velocity_north[end] * (query[reach] - knots[end])
        out_velocity_east[reach] = velocity_east[end]
        out_velocity_north[reach] = velocity_north[end]

    if aft_offset_m:
        speed = np.hypot(out_velocity_east, out_velocity_north)
        moving = np.nan_to_num(speed) > 0.25
        out_east[moving] -= aft_offset_m * out_velocity_east[moving] / speed[moving]
        out_north[moving] -= aft_offset_m * out_velocity_north[moving] / speed[moving]

    return out_east, out_north, out_velocity_east, out_velocity_north


def resample_ground_truth_path(
    path: GroundTruthPath,
    times_s: FloatArray,
    start_time: datetime,
    depth_m: float = 0.0,
    max_extrapolation_s: float = 0.0,
    aft_offset_m: float = 0.0,
    state_metadata: dict[str, Any] | None = None,
) -> GroundTruthPath:
    """Resample a sparse path onto explicit times, ready to plot or drive a simulator.

    Parameters
    ----------
    path : GroundTruthPath
        Sparse Cartesian path, ``[x, vx, y, vy, ...]``, with a velocity on every state.
    times_s : numpy.ndarray
        Times to sample at, in seconds from ``start_time``. Those the path does not cover
        are dropped.
    start_time : datetime
        Time corresponding to ``t = 0``.
    depth_m : float, optional
        Source depth below the surface, in metres (positive). The states hold
        ``z = -depth_m``, Blue Pebble's convention. Default 0.
    max_extrapolation_s : float, optional
        How far beyond the path's ends to dead-reckon, in seconds. Default 0.
    aft_offset_m : float, optional
        Distance of the acoustic centre behind the reported position, in metres. Default 0.
    state_metadata : dict, optional
        Metadata for each state, which propagation models read the position mapping from.
        Defaults to the mapping of a six-element ``[x, vx, y, vy, z, vz]`` state.

    Returns
    -------
    GroundTruthPath
        One state per covered time, with the source path's metadata.

    """
    times_s = np.asarray(times_s, dtype=np.float64)
    east, north, velocity_east, velocity_north = interpolate_ground_truth(
        path,
        times_s,
        start_time,
        max_extrapolation_s=max_extrapolation_s,
        aft_offset_m=aft_offset_m,
    )
    metadata = (
        {"position_mapping": [0, 2, 4], "velocity_mapping": [1, 3, 5]}
        if state_metadata is None
        else state_metadata
    )
    states = [
        GroundTruthState(
            StateVector(
                [
                    east[index],
                    velocity_east[index],
                    north[index],
                    velocity_north[index],
                    -float(depth_m),
                    0.0,
                ]
            ),
            timestamp=start_time + timedelta(seconds=float(times_s[index])),
            metadata=metadata,
        )
        for index in np.flatnonzero(np.isfinite(east))
    ]
    resampled = GroundTruthPath(states)
    resampled.metadata.update(path.metadata)
    return resampled

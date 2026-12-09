"""Unit tests for SonarPlatform, TowedArray and its tow chain."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
    KnownTurnRate,
)
from stonesoup.types.array import StateVector
from stonesoup.types.groundtruth import GroundTruthState
from stonesoup.types.state import State

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

_T0 = datetime(2024, 1, 1)
_T1 = _T0 + timedelta(seconds=1)
_T2 = _T0 + timedelta(seconds=2)


@pytest.fixture
def bp():
    """Import the real platform and array modules without leaking caching into other tests."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble.arrays import base, towedarray
    from bluepebble.platform import SonarPlatform

    yield SimpleNamespace(SonarPlatform=SonarPlatform, base=base, towedarray=towedarray)
    restore_real_bluepebble_imports(snapshot)


def _make_platform(bp, velocity_x=5.0, z=5.0, velocity_mapping=(1, 3, 5), **kwargs):
    """Return a SonarPlatform moving at a constant velocity along +x."""
    state = GroundTruthState([0.0, velocity_x, 0.0, 0.0, z, 0.0], timestamp=_T0)
    platform_kwargs = dict(
        states=state,
        position_mapping=[0, 2, 4],
        transition_models=[CombinedLinearGaussianTransitionModel([ConstantVelocity(0.0)] * 3)],
        transition_times=[timedelta(seconds=60)],
    )
    if velocity_mapping is not None:
        platform_kwargs["velocity_mapping"] = list(velocity_mapping)
    platform_kwargs.update(kwargs)
    return bp.SonarPlatform(**platform_kwargs)


def _make_mounted(
    bp,
    num_sensors=2,
    cable_length_m=10.0,
    sensor_spacing_m=5.0,
    array_depth_m=5.0,
    platform_kwargs=None,
    **array_kwargs,
):
    """Return a ``(platform, array)`` pair with a TowedArray mounted on a SonarPlatform."""
    platform = _make_platform(bp, **(platform_kwargs or {}))
    array = bp.towedarray.TowedArray(
        num_sensors=num_sensors,
        cable_length_m=cable_length_m,
        sensor_spacing_m=sensor_spacing_m,
        array_depth_m=array_depth_m,
        **array_kwargs,
    )
    platform.add_sensor(array)
    return platform, array


# ---------------------------------------------------------------------------
# Tow chain
# ---------------------------------------------------------------------------


def _chain(bp, tow=(0.0, 0.0, 0.0), **kwargs):
    """Return a tow chain laid out straight astern of ``tow`` along -x."""
    settings = dict(cable_length_m=10.0, num_sensors=1, sensor_spacing_m=5.0, array_depth_m=0.0)
    settings.update(kwargs)
    chain = bp.towedarray._TowChain(**settings)
    chain.lay_astern(StateVector(tow), np.array([-1.0, 0.0]))
    return chain


def _follow(chain, *tow_points):
    """Move the chain's tow point through ``tow_points`` in turn."""
    for tow in tow_points:
        chain.follow(StateVector(tow))


def test_chain_lays_sensors_astern_at_the_cable_reach_then_the_spacing(bp) -> None:
    """A 13 m cable dropping 5 m reaches 12 m astern, then each sensor is one spacing further."""
    chain = _chain(
        bp,
        (0.0, 0.0, 100.0),
        cable_length_m=13.0,
        num_sensors=3,
        sensor_spacing_m=2.0,
        array_depth_m=95.0,
    )

    np.testing.assert_allclose(
        chain.sensors, [[-12.0, 0.0, 95.0], [-14.0, 0.0, 95.0], [-16.0, 0.0, 95.0]]
    )


def test_chain_sensors_follow_the_tow_points_path_round_a_corner(bp) -> None:
    """Sensors stay their distance behind the tow point measured along its path, not across."""
    chain = _chain(bp, num_sensors=2)

    _follow(chain, (0.0, 4.0, 0.0))
    np.testing.assert_allclose(chain.sensors, [[-6.0, 0.0, 0.0], [-11.0, 0.0, 0.0]])

    _follow(chain, (0.0, 12.0, 0.0))
    np.testing.assert_allclose(chain.sensors, [[0.0, 2.0, 0.0], [-3.0, 0.0, 0.0]])


def test_chain_depends_on_the_distance_towed_not_on_the_step_lengths(bp) -> None:
    """Uneven steps along one path, as from a change of speed, leave the sensors in one place."""
    even = _chain(bp, num_sensors=2)
    uneven = _chain(bp, num_sensors=2)

    _follow(even, (0.0, 4.0, 0.0), (0.0, 8.0, 0.0), (0.0, 12.0, 0.0))
    _follow(uneven, (0.0, 4.0, 0.0), (0.0, 4.5, 0.0), (0.0, 12.0, 0.0))

    np.testing.assert_allclose(uneven.sensors, even.sensors, atol=1e-12)


def test_chain_move_of_zero_length_changes_nothing(bp) -> None:
    """A tow point that has not moved adds nothing to the path and leaves the sensors alone."""
    chain = _chain(bp, num_sensors=2)
    _follow(chain, (0.0, 4.0, 0.0))
    path, sensors = chain.path_xy.copy(), chain.sensors.copy()

    _follow(chain, (0.0, 4.0, 0.0))

    np.testing.assert_array_equal(chain.path_xy, path)
    np.testing.assert_array_equal(chain.sensors, sensors)


def test_chain_change_of_tow_depth_slides_the_sensors_along_the_path(bp) -> None:
    """Raising the tow point to the array's depth lengthens the cable's reach from 12 m to 13 m."""
    chain = _chain(bp, (0.0, 0.0, 100.0), cable_length_m=13.0, array_depth_m=95.0)
    _follow(chain, (0.0, 20.0, 100.0))
    np.testing.assert_allclose(chain.sensors, [[0.0, 8.0, 95.0]])

    _follow(chain, (0.0, 20.0, 95.0))

    np.testing.assert_allclose(chain.sensors, [[0.0, 7.0, 95.0]])


@pytest.mark.parametrize("cable_length_m", [10.0, 5.0])
def test_chain_cable_no_longer_than_its_drop_hangs_straight_down(bp, cable_length_m) -> None:
    """A cable exactly as long as its 10 m drop, or shorter, has no horizontal reach."""
    chain = _chain(bp, (0.0, 0.0, 20.0), cable_length_m=cable_length_m, array_depth_m=10.0)

    _follow(chain, (3.0, 4.0, 20.0))

    np.testing.assert_allclose(chain.sensors, [[3.0, 4.0, 10.0]], atol=1e-12)


def test_chain_drops_the_path_behind_the_last_sensor(bp) -> None:
    """Only the segment the last sensor is on, and the path ahead of it, are kept."""
    chain = _chain(bp, num_sensors=2)

    _follow(chain, *[(float(x), 0.0, 0.0) for x in range(1, 101)])

    # The last sensor is 15 m behind the tow point at x = 100.
    np.testing.assert_allclose(chain.path_xy[:, 0], np.arange(85.0, 101.0))
    np.testing.assert_allclose(chain.arc_length_m, np.arange(16.0))


def test_chain_looks_up_beyond_the_kept_path_along_its_first_segment(bp) -> None:
    """Behind the oldest kept position the path runs straight on, not along the dropped path."""
    chain = _chain(bp, (0.0, 0.0, 100.0), cable_length_m=13.0, array_depth_m=95.0)
    # The sensor reaches the corner at (100, 0), so the path behind it is dropped.
    _follow(chain, (100.0, 0.0, 100.0), (100.0, 12.0, 100.0))
    np.testing.assert_allclose(chain.path_xy, [[100.0, 0.0], [100.0, 12.0]])

    _follow(chain, (100.0, 12.0, 95.0))

    np.testing.assert_allclose(chain.sensors, [[100.0, -1.0, 95.0]], atol=1e-12)


def test_platform_state_position_returns_platform_xyz(bp) -> None:
    """PlatformState.position should take x/y/z from the platform's state vector."""
    platform_state = State(StateVector([1.0, 9.0, 2.0, 8.0, 3.0, 7.0]))
    state = bp.towedarray.PlatformState(
        timestamp=_T0,
        host=bp.base.HostState(state=platform_state, heading_rad=0.0),
        array=bp.base.ArrayState(
            num_sensors=1,
            state_vector=np.zeros((3, 1)),
            ref_state_vector=StateVector([0.0, 0.0, 0.0]),
        ),
    )

    np.testing.assert_allclose(state.position.ravel(), [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# SonarPlatform
# ---------------------------------------------------------------------------


def test_platform_depth_reads_z_from_position(bp) -> None:
    """SonarPlatform.depth should be the z-component of position."""
    platform = _make_platform(bp, z=150.0)

    assert platform.depth == 150.0


def test_platform_move_cascades_to_mounted_arrays(bp) -> None:
    """move() should advance the platform, then call every mounted array's hook."""
    calls = []

    class _RecordingArray(bp.base.SensorArray):
        def _on_platform_moved(self, timestamp, **kwargs):
            calls.append((timestamp, self.position[0, 0]))

    platform = _make_platform(bp)
    platform.add_sensor(_RecordingArray())
    platform.move(_T1)

    assert calls == [(_T1, 5.0)]


def test_platform_initialises_arrays_passed_to_its_constructor(bp) -> None:
    """Arrays given through ``sensors=`` should be mounted exactly as add_sensor mounts them."""
    array = bp.towedarray.TowedArray(
        num_sensors=3, cable_length_m=10.0, sensor_spacing_m=5.0, array_depth_m=5.0
    )
    platform = _make_platform(bp, sensors=[array])

    assert platform.arrays == (array,)
    assert array.movement_controller is platform.movement_controller
    assert array.array.num_sensors == 3
    assert [state.timestamp for state in array.platform_history] == [_T0]


def test_platform_arrays_lists_only_sensor_arrays(bp) -> None:
    """Stone Soup sensors mounted alongside arrays are not listed as arrays."""
    from stonesoup.sensor.passive import PassiveElevationBearing

    platform, array = _make_mounted(bp)
    platform.add_sensor(
        PassiveElevationBearing(ndim_state=6, mapping=[0, 2, 4], noise_covar=np.eye(2))
    )

    assert len(platform.sensors) == 2
    assert platform.arrays == (array,)


# ---------------------------------------------------------------------------
# TowedArray – mounting and initial layout
# ---------------------------------------------------------------------------


def test_unmounted_array_raises_clear_error(bp) -> None:
    """Querying an array before it is mounted should say how to mount it."""
    array = bp.towedarray.TowedArray(
        num_sensors=2, cable_length_m=10.0, sensor_spacing_m=5.0, array_depth_m=5.0
    )

    assert array.platform_history == []
    with pytest.raises(ValueError, match="add_sensor"):
        _ = array.array


def test_mounting_creates_sensors_and_records_initial_state(bp) -> None:
    """Mounting should lay out every sensor and record the platform's current state."""
    _, array = _make_mounted(bp, num_sensors=3)

    assert array.array.state_vector.shape == (3, 3)
    assert [state.timestamp for state in array.platform_history] == [_T0]


def test_sensors_trail_astern_at_cable_length_then_spacing(bp) -> None:
    """At the platform's depth, sensors sit cable_length_m, then sensor_spacing_m, astern."""
    _, array = _make_mounted(bp, num_sensors=3, cable_length_m=10.0, sensor_spacing_m=5.0)

    np.testing.assert_allclose(array.array.state_vector[0], [-10.0, -15.0, -20.0])
    np.testing.assert_allclose(array.array.state_vector[2], [5.0, 5.0, 5.0])


def test_mounting_offset_moves_the_tow_point(bp) -> None:
    """Stone Soup's mounting_offset sets the tow point relative to the platform reference."""
    platform, array = _make_mounted(
        bp, num_sensors=1, cable_length_m=10.0, mounting_offset=StateVector([-10.0, 0.0, 0.0])
    )
    np.testing.assert_allclose(array.position.ravel(), [-10.0, 0.0, 5.0])
    np.testing.assert_allclose(array.array.state_vector[:, 0], [-20.0, 0.0, 5.0])

    platform.move(_T1)

    np.testing.assert_allclose(array.array.state_vector[:, 0], [-15.0, 0.0, 5.0])


def test_velocity_mapping_comes_from_the_platform(bp) -> None:
    """The heading should use the platform movement controller's velocity mapping."""
    platform, array = _make_mounted(bp, platform_kwargs={"velocity_mapping": None})

    assert list(platform.movement_controller.velocity_mapping) == [1, 3, 5]
    assert array.platform_history[0].host.heading_rad == 0.0


def test_initialise_raises_when_segment_too_short_for_depth(bp) -> None:
    """A ValueError is raised when the cable cannot span the depth difference."""
    with pytest.raises(ValueError, match="too short"):
        _make_mounted(bp, cable_length_m=50.0, array_depth_m=100.0, platform_kwargs={"z": 0.0})


def test_initialise_exact_boundary_does_not_raise(bp) -> None:
    """A cable exactly as long as the depth difference hangs straight down."""
    _, array = _make_mounted(
        bp, num_sensors=1, cable_length_m=100.0, array_depth_m=100.0, platform_kwargs={"z": 0.0}
    )

    np.testing.assert_allclose(array.array.state_vector[:, 0], [0.0, 0.0, 100.0])


def test_initialise_uses_zero_velocity_fallback_heading(bp) -> None:
    """A stationary platform lays the array out along -x."""
    _, array = _make_mounted(bp, num_sensors=1, platform_kwargs={"velocity_x": 0.0})

    np.testing.assert_allclose(array.sensors[0].state.state_vector[0, 0], -10.0)


# ---------------------------------------------------------------------------
# TowedArray – state capture and lookups
# ---------------------------------------------------------------------------


def test_capture_platform_state_skips_missing_platform_state(bp) -> None:
    """_capture_platform_state should do nothing for a timestamp the platform never reached."""
    _, array = _make_mounted(bp)

    array._capture_platform_state(_T2)

    assert len(array.platform_history) == 1


def test_capture_platform_state_skips_when_sensor_states_missing(bp) -> None:
    """If the platform reached a timestamp but the sensors did not, nothing is recorded."""
    platform, array = _make_mounted(bp)
    platform.movement_controller.move(_T1)  # bypass the cascade, so the sensors stay at _T0

    array._capture_platform_state(_T1)

    assert [state.timestamp for state in array.platform_history] == [_T0]


def test_move_advances_platform_and_sensors_and_records_state(bp) -> None:
    """platform.move() should update every sensor and append a new PlatformState."""
    platform, array = _make_mounted(bp, num_sensors=2)

    platform.move(_T1)

    assert [state.timestamp for state in array.platform_history] == [_T0, _T1]
    assert array.platform_history[1].host.state.state_vector[0, 0] == 5.0
    assert all(sensor.state.timestamp == _T1 for sensor in array.sensors)


def test_get_platform_state_at_returns_matching_state_or_none(bp) -> None:
    """get_platform_state_at should find recorded timestamps and return None otherwise."""
    platform, array = _make_mounted(bp)
    platform.move(_T1)

    assert array.get_platform_state_at(_T1).timestamp == _T1
    assert array.get_platform_state_at(_T2) is None


def test_heading_due_minus_x_is_minus_pi(bp) -> None:
    """Heading follows the [-pi, pi) convention: due -x is -pi, not arctan2's +pi."""
    platform, array = _make_mounted(bp, platform_kwargs={"velocity_x": -5.0})
    platform.move(_T1)

    assert array.get_platform_state_at(_T1).host.heading_rad == -np.pi


def test_captured_states_match_every_sensor_over_several_moves(bp) -> None:
    """Each captured PlatformState holds the platform and sensor states at its own timestamp."""
    platform, array = _make_mounted(bp, num_sensors=3)
    timestamps = [_T0 + timedelta(seconds=i) for i in range(6)]
    for timestamp in timestamps[1:]:
        platform.move(timestamp)

    for timestamp in timestamps:
        captured = array.get_platform_state_at(timestamp)
        sensor_states = array.get_sensor_states_at(timestamp)
        assert captured is not None and sensor_states is not None
        assert captured.host.state is array.get_host_state_at(timestamp)
        np.testing.assert_array_equal(
            captured.array.state_vector, np.hstack([s.state_vector for s in sensor_states])
        )


def test_get_platform_state_at_returns_the_first_capture_for_a_repeated_timestamp(bp) -> None:
    """Moving to the same time twice records two states; lookups return the first."""
    platform, array = _make_mounted(bp)
    platform.move(_T1)
    platform.move(_T1)

    assert [state.timestamp for state in array.platform_history] == [_T0, _T1, _T1]
    assert array.get_platform_state_at(_T1) is array.platform_history[1]


def test_get_platform_state_at_finds_states_added_to_the_history_directly(bp) -> None:
    """Entries appended to platform_history outside move() are still found."""
    platform, array = _make_mounted(bp)
    platform.move(_T1)
    extra = bp.towedarray.PlatformState(
        timestamp=_T2, host=array.platform_history[1].host, array=array.platform_history[1].array
    )
    array.platform_history.append(extra)

    assert array.get_platform_state_at(_T2) is extra


def test_get_host_state_at_returns_matching_state_or_none(bp) -> None:
    """get_host_state_at should return the platform's own state, or None if absent."""
    platform, array = _make_mounted(bp)
    platform.move(_T1)

    assert array.get_host_state_at(_T1) is platform.states[-1]
    assert array.get_host_state_at(_T2) is None


def test_get_sensor_states_at_returns_all_states_or_none(bp) -> None:
    """get_sensor_states_at returns one state per sensor, or None if any is missing."""
    platform, array = _make_mounted(bp, num_sensors=2)
    platform.move(_T1)

    states = array.get_sensor_states_at(_T1)
    assert [state.timestamp for state in states] == [_T1, _T1]
    assert array.get_sensor_states_at(_T2) is None


def test_reference_sensor_and_axis(bp) -> None:
    """ref_state_vector is the chosen sensor; the axis points forward along the line."""
    _, array = _make_mounted(bp, num_sensors=3, reference_sensor_idx=2)

    state = array.array
    reference = array.sensors[2].state.state_vector
    np.testing.assert_array_equal(state.ref_state_vector, reference)
    np.testing.assert_allclose(state.axis.ravel(), [1.0, 0.0, 0.0])
    assert state.num_sensors == 3


def test_host_and_sensor_paths(bp) -> None:
    """host_path and sensor_paths should hold one row per recorded timestamp."""
    platform, array = _make_mounted(bp, num_sensors=2)
    platform.move(_T1)
    platform.move(_T2)

    np.testing.assert_allclose(array.host_path[:, 0], [0.0, 5.0, 10.0])
    assert [path.shape for path in array.sensor_paths] == [(3, 3), (3, 3)]


def test_array_with_no_sensors_has_empty_lookups(bp) -> None:
    """An array with no sensors records nothing and returns empty sensor lookups."""
    _, array = _make_mounted(bp, num_sensors=0)

    assert array.platform_history == []
    assert array.get_sensor_states_at(_T0) == []
    assert array.sensor_paths == []


def test_sensor_paths_are_empty_when_no_state_is_captured(bp) -> None:
    """With the captured history cleared, every sensor's path is an empty (0, 3) array."""
    _, array = _make_mounted(bp, num_sensors=2)
    array.platform_history.clear()

    assert [path.shape for path in array.sensor_paths] == [(0, 3), (0, 3)]


# ---------------------------------------------------------------------------
# TowedArray: following the tow point's path
# ---------------------------------------------------------------------------


def _turning_platform(bp, speed=5.0, turn_deg=90.0, rate_deg_s=3.0, z=0.0):
    """Return a platform that runs along +x for 20 s, turns to port, then runs straight."""
    straight = CombinedLinearGaussianTransitionModel([ConstantVelocity(0.0)] * 3)
    turning = CombinedLinearGaussianTransitionModel(
        [
            KnownTurnRate(
                turn_noise_diff_coeffs=np.array([0.0, 0.0]), turn_rate=np.deg2rad(rate_deg_s)
            ),
            ConstantVelocity(0.0),
        ]
    )
    return _make_platform(
        bp,
        velocity_x=speed,
        z=z,
        transition_models=[straight, turning, straight],
        transition_times=[
            timedelta(seconds=20),
            timedelta(seconds=turn_deg / rate_deg_s),
            timedelta(seconds=3600),
        ],
    )


def _mount(bp, platform, **array_kwargs):
    """Mount a four-sensor array at the platform's depth and return it."""
    settings = dict(num_sensors=4, cable_length_m=400.0, sensor_spacing_m=5.0, array_depth_m=0.0)
    settings.update(array_kwargs)
    array = bp.towedarray.TowedArray(**settings)
    platform.add_sensor(array)
    return array


def _course_error_deg(array, platform) -> float:
    """Angle between the array's forward axis and the platform's velocity, in degrees."""
    axis = np.asarray(array.array.axis, dtype=float).ravel()[:2]
    velocity = np.asarray(platform.state_vector, dtype=float).ravel()[[1, 3]]
    cosine = axis @ velocity / (np.linalg.norm(axis) * np.linalg.norm(velocity))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _on_track(track, point):
    """Return the arc length along the polyline ``track`` nearest ``point``, and the gap to it."""
    starts, segments = track[:-1], np.diff(track, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    fractions = np.clip(np.einsum("ij,ij->i", point - starts, segments) / lengths**2, 0.0, 1.0)
    gaps = np.linalg.norm(starts + fractions[:, np.newaxis] * segments - point, axis=1)
    nearest = int(np.argmin(gaps))
    arc = np.concatenate(([0.0], np.cumsum(lengths)))
    return arc[nearest] + fractions[nearest] * lengths[nearest], gaps[nearest]


def test_cable_segment_length_is_removed(bp) -> None:
    """Passing the removed cable_segment_length_m says so, and why."""
    with pytest.raises(TypeError, match="cable_segment_length_m was removed.*no links"):
        bp.towedarray.TowedArray(
            num_sensors=2,
            cable_length_m=10.0,
            sensor_spacing_m=5.0,
            array_depth_m=5.0,
            cable_segment_length_m=10.0,
        )


def test_cable_nodes_divide_the_cable_into_lengths_of_at_most_10_m(bp) -> None:
    """A 25 m cable is three lengths of 25/3 m, so two nodes, laid out astern."""
    _, array = _make_mounted(bp, cable_length_m=25.0)

    np.testing.assert_allclose(array.cable_nodes, [[-25 / 3, 0.0, 5.0], [-50 / 3, 0.0, 5.0]])


@pytest.mark.parametrize("settings", [{"cable_length_m": 10.0}, {"num_sensors": 0}])
def test_cable_nodes_are_empty_for_one_length_or_no_sensors(bp, settings) -> None:
    """A cable of 10 m or less has no node between its ends, and nor does an empty array."""
    _, array = _make_mounted(bp, **settings)

    assert array.cable_nodes.shape == (0, 3)


def test_cable_runs_straight_in_depth(bp) -> None:
    """Nodes step evenly from the tow point's depth to the array's, along a straight cable."""
    _, array = _make_mounted(
        bp, num_sensors=1, cable_length_m=100.0, array_depth_m=-30.0, platform_kwargs={"z": 0.0}
    )

    # Ten lengths of 10 m, each dropping 3 m; the cable reaches sqrt(100^2 - 30^2) astern.
    reach = np.sqrt(100.0**2 - 30.0**2)
    fractions = np.arange(1, 10) / 10
    np.testing.assert_allclose(array.cable_nodes[:, 2], -30.0 * fractions)
    np.testing.assert_allclose(array.cable_nodes[:, 0], -reach * fractions)
    np.testing.assert_allclose(array.array.state_vector[:, 0], [-reach, 0.0, -30.0])


def test_cable_and_sensors_move_with_the_tow_point_on_a_straight_course(bp) -> None:
    """On a straight course everything moves with the tow point, keeping its distance astern."""
    platform, array = _make_mounted(bp, num_sensors=3, cable_length_m=40.0)

    for step in range(1, 6):
        platform.move(_T0 + timedelta(seconds=step))

    np.testing.assert_allclose(array.array.state_vector[0], [-15.0, -20.0, -25.0], atol=1e-9)
    np.testing.assert_allclose(array.cable_nodes[:, 0], [15.0, 5.0, -5.0], atol=1e-9)


def test_cable_and_sensors_follow_the_platforms_track_through_a_turn(bp) -> None:
    """Every node and sensor is on the track, the sensors one spacing apart along it."""
    platform = _turning_platform(bp)
    array = _mount(bp, platform, num_sensors=8, cable_length_m=400.0)
    # The array is laid out straight astern of the platform's first position.
    track = [np.array([-1000.0, 0.0]), np.asarray(platform.position, dtype=float).ravel()[:2]]

    for step in range(1, 151):  # the turn ends at 50 s
        platform.move(_T0 + timedelta(seconds=step))
        track.append(np.asarray(platform.position, dtype=float).ravel()[:2])
        polyline = np.array(track)
        tow_arc, _ = _on_track(polyline, track[-1])
        sensors = [_on_track(polyline, point) for point in array.array.state_vector[:2].T]
        nodes = [_on_track(polyline, point) for point in array.cable_nodes[:, :2]]

        assert max(gap for _, gap in sensors + nodes) < 1e-9
        behind = tow_arc - np.array([arc for arc, _ in sensors])
        np.testing.assert_allclose(behind, 400.0 + 5.0 * np.arange(8), atol=1e-9)


def test_array_is_on_the_new_course_once_towed_through_the_turn(bp) -> None:
    """The array bends while on the turn and is straight on the new course once past it."""
    platform = _turning_platform(bp)
    array = _mount(bp, platform)

    # The turn covers 100 m to 250 m of the track; the sensors are 400 m to 415 m behind.
    for step in range(1, 101):
        platform.move(_T0 + timedelta(seconds=step))
    assert _course_error_deg(array, platform) > 10.0

    for step in range(101, 141):
        platform.move(_T0 + timedelta(seconds=step))
    assert _course_error_deg(array, platform) < 1e-6


def test_repr_contains_configuration_parameters(bp) -> None:
    """The repr should show the array's configuration."""
    _, array = _make_mounted(bp, num_sensors=4, cable_length_m=20.0)

    assert repr(array) == (
        "TowedArray(num_sensors=4, cable_length_m=20.0, sensor_spacing_m=5.0, array_depth_m=5.0)"
    )

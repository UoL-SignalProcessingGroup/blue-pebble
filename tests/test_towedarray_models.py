"""Unit tests for SonarPlatform, TowedArray and the towed-array follower models."""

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
# Follower models
# ---------------------------------------------------------------------------


def test_follower_model_uses_default_direction_when_positions_overlap(bp) -> None:
    """Follower should fall back to the -x direction when leader and follower overlap."""
    leader = SimpleNamespace(position=StateVector([10.0, 5.0, 2.0]))
    model = bp.towedarray._FollowerModel(leader=leader, offset=4.0)

    new_position = model.function(State(StateVector([10.0, 5.0, 2.0])))

    np.testing.assert_allclose(new_position.ravel(), [14.0, 5.0, 2.0])


def test_follower_model_moves_toward_leader_with_configured_offset(bp) -> None:
    """Follower should end up exactly ``offset`` behind the leader."""
    leader = SimpleNamespace(position=StateVector([3.0, 4.0, 0.0]))
    model = bp.towedarray._FollowerModel(leader=leader, offset=1.0)

    new_position = model.function(State(StateVector([0.0, 0.0, 0.0])))

    np.testing.assert_allclose(new_position.ravel(), [2.4, 3.2, 0.0], atol=1e-12)


def test_follower_model_with_zero_offset_places_follower_at_leader(bp) -> None:
    """A zero offset puts the follower on the leader."""
    leader = SimpleNamespace(position=StateVector([7.0, -2.0, 3.0]))
    model = bp.towedarray._FollowerModel(leader=leader, offset=0.0)

    new_position = model.function(State(StateVector([0.0, 0.0, 0.0])))

    np.testing.assert_allclose(new_position.ravel(), [7.0, -2.0, 3.0])


def test_follower_model_extra_kwargs_are_ignored(bp) -> None:
    """Transition-model keyword arguments (e.g. time_interval) should not change the result."""
    leader = SimpleNamespace(position=StateVector([3.0, 4.0, 0.0]))
    model = bp.towedarray._FollowerModel(leader=leader, offset=1.0)
    state = State(StateVector([0.0, 0.0, 0.0]))

    np.testing.assert_array_equal(
        model.function(state, time_interval=timedelta(seconds=1), noise=False),
        model.function(state),
    )


def test_towed_array_follower_model_handles_zero_horizontal_distance(bp) -> None:
    """If the slant offset is shorter than the depth gap, the horizontal offset is zero."""
    leader = SimpleNamespace(position=StateVector([5.0, 1.0, 120.0]))
    model = bp.towedarray._TowedArrayFollowerModel(leader=leader, offset=10.0, array_depth_m=60.0)

    new_position = model.function(State(StateVector([5.0, 1.0, 80.0])))

    np.testing.assert_allclose(new_position.ravel(), [5.0, 1.0, 60.0])


def test_towed_array_follower_model_keeps_depth_and_applies_horizontal_offset(bp) -> None:
    """Follower should keep the array depth and take its horizontal offset from the slant."""
    leader = SimpleNamespace(position=StateVector([10.0, 0.0, 100.0]))
    model = bp.towedarray._TowedArrayFollowerModel(leader=leader, offset=13.0, array_depth_m=95.0)

    new_position = model.function(State(StateVector([4.0, 0.0, 100.0])))

    # horizontal offset = sqrt(13^2 - 5^2) = 12
    np.testing.assert_allclose(new_position.ravel(), [-2.0, 0.0, 95.0], atol=1e-12)


def test_towed_array_follower_model_uses_default_xy_direction_when_positions_overlap(bp) -> None:
    """When leader and follower share an XY position, fall back to the -x direction."""
    leader = SimpleNamespace(position=StateVector([5.0, 3.0, 100.0]))
    model = bp.towedarray._TowedArrayFollowerModel(leader=leader, offset=30.0, array_depth_m=90.0)

    new_position = model.function(State(StateVector([5.0, 3.0, 90.0])))

    np.testing.assert_allclose(new_position.ravel(), [5.0 + np.sqrt(800), 3.0, 90.0])


def test_towed_array_follower_model_exact_depth_boundary_gives_zero_horizontal(bp) -> None:
    """A slant offset equal to the depth gap leaves no horizontal offset."""
    leader = SimpleNamespace(position=StateVector([0.0, 0.0, 20.0]))
    model = bp.towedarray._TowedArrayFollowerModel(leader=leader, offset=10.0, array_depth_m=10.0)

    new_position = model.function(State(StateVector([-5.0, 0.0, 10.0])))

    np.testing.assert_allclose(new_position.ravel(), [0.0, 0.0, 10.0], atol=1e-12)


def test_towed_array_follower_model_zero_depth_difference_uses_full_slant_as_horizontal(
    bp,
) -> None:
    """At the leader's depth, the whole slant offset is horizontal."""
    leader = SimpleNamespace(position=StateVector([10.0, 0.0, 50.0]))
    model = bp.towedarray._TowedArrayFollowerModel(leader=leader, offset=4.0, array_depth_m=50.0)

    new_position = model.function(State(StateVector([0.0, 0.0, 50.0])))

    np.testing.assert_allclose(new_position.ravel(), [6.0, 0.0, 50.0], atol=1e-12)


def test_platform_state_position_returns_platform_xyz(bp) -> None:
    """PlatformState.position should take x/y/z from the platform's state vector."""
    platform_state = State(StateVector([1.0, 9.0, 2.0, 8.0, 3.0, 7.0]))
    state = bp.towedarray.PlatformState(
        timestamp=_T0,
        host=bp.towedarray.HostState(state=platform_state, heading_rad=0.0),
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
    assert len(array.towed_sensors) == 3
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

    assert array.towed_sensors == [] and array.platform_history == []
    with pytest.raises(ValueError, match="add_sensor"):
        _ = array.array


def test_mounting_creates_sensors_and_records_initial_state(bp) -> None:
    """Mounting should lay out every sensor and record the platform's current state."""
    _, array = _make_mounted(bp, num_sensors=3)

    assert len(array.towed_sensors) == 3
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

    np.testing.assert_allclose(array.towed_sensors[0].state.state_vector[0, 0], -10.0)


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
    assert all(sensor.state.timestamp == _T1 for sensor in array.towed_sensors)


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
    reference = array.towed_sensors[2].state.state_vector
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


def test_sensor_paths_returns_empty_array_for_sensor_with_no_states(bp) -> None:
    """A sensor whose history has been cleared gives an empty (0, 3) path."""
    _, array = _make_mounted(bp, num_sensors=1)
    array.towed_sensors[0].states.clear()

    assert array.sensor_paths[0].shape == (0, 3)


# ---------------------------------------------------------------------------
# TowedArray: bending tow cable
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


def test_cable_is_rigid_by_default(bp) -> None:
    """Without cable_segment_length_m the cable is one link and has no nodes."""
    _, array = _make_mounted(bp)

    assert array.cable_nodes.shape == (0, 3)


def test_cable_is_divided_into_the_fewest_equal_links(bp) -> None:
    """A 10 m cable in links of at most 4 m is three links, so two nodes, laid out astern."""
    _, array = _make_mounted(bp, cable_length_m=10.0, cable_segment_length_m=4.0)

    np.testing.assert_allclose(array.cable_nodes, [[-10 / 3, 0.0, 5.0], [-20 / 3, 0.0, 5.0]])


@pytest.mark.parametrize("segment", [10.0, 25.0])
def test_cable_no_shorter_than_one_segment_stays_rigid(bp, segment) -> None:
    """A segment length that does not divide the cable leaves it as one rigid link."""
    _, array = _make_mounted(bp, cable_length_m=10.0, cable_segment_length_m=segment)

    assert array.cable_nodes.shape == (0, 3)


@pytest.mark.parametrize("segment", [0.0, -5.0])
def test_cable_segment_length_must_be_positive(bp, segment) -> None:
    """A zero or negative segment length is rejected when the array is built."""
    with pytest.raises(ValueError, match="cable_segment_length_m must be positive"):
        bp.towedarray.TowedArray(
            num_sensors=2,
            cable_length_m=10.0,
            sensor_spacing_m=5.0,
            array_depth_m=5.0,
            cable_segment_length_m=segment,
        )


def test_bending_cable_does_not_change_the_initial_layout(bp) -> None:
    """Laid out straight, a bending cable puts the sensors where a rigid one does."""
    kwargs = dict(num_sensors=3, cable_length_m=100.0, array_depth_m=-30.0)
    _, rigid = _make_mounted(bp, platform_kwargs={"z": 0.0}, **kwargs)
    _, bending = _make_mounted(
        bp, platform_kwargs={"z": 0.0}, cable_segment_length_m=25.0, **kwargs
    )

    np.testing.assert_allclose(bending.array.state_vector, rigid.array.state_vector)


def test_bending_cable_runs_straight_in_depth(bp) -> None:
    """Nodes step evenly from the tow point's depth to the array's, one link apart."""
    _, array = _make_mounted(
        bp,
        num_sensors=1,
        cable_length_m=100.0,
        array_depth_m=-30.0,
        cable_segment_length_m=25.0,
        platform_kwargs={"z": 0.0},
    )

    # Four links of 25 m, each dropping 7.5 m, so each reaches sqrt(25^2 - 7.5^2) astern.
    reach = np.sqrt(25.0**2 - 7.5**2)
    np.testing.assert_allclose(array.cable_nodes[:, 2], [-7.5, -15.0, -22.5])
    np.testing.assert_allclose(array.cable_nodes[:, 0], [-reach, -2 * reach, -3 * reach])
    np.testing.assert_allclose(array.array.state_vector[:, 0], [-4 * reach, 0.0, -30.0])


def test_bending_cable_matches_rigid_cable_on_a_straight_course(bp) -> None:
    """With no turn there is nothing to bend, so the sensors move as with a rigid cable."""
    platform_rigid, rigid = _make_mounted(bp, num_sensors=3, cable_length_m=40.0)
    platform_bending, bending = _make_mounted(
        bp, num_sensors=3, cable_length_m=40.0, cable_segment_length_m=10.0
    )

    for step in range(1, 6):
        timestamp = _T0 + timedelta(seconds=step)
        platform_rigid.move(timestamp)
        platform_bending.move(timestamp)

    np.testing.assert_allclose(bending.array.state_vector, rigid.array.state_vector, atol=1e-9)
    np.testing.assert_allclose(bending.cable_nodes[:, 0], [15.0, 5.0, -5.0], atol=1e-9)


def test_bending_cable_keeps_its_link_lengths_through_a_turn(bp) -> None:
    """Every link, from the tow point to the first sensor, stays one link length long."""
    platform = _turning_platform(bp, z=0.0)
    array = _mount(bp, platform, array_depth_m=-30.0, cable_segment_length_m=10.0)

    for step in range(1, 61):
        platform.move(_T0 + timedelta(seconds=step))
        chain = np.vstack(
            [
                np.asarray(array.position, dtype=float).ravel(),
                array.cable_nodes,
                array.array.state_vector[:, 0],
            ]
        )
        np.testing.assert_allclose(np.linalg.norm(np.diff(chain, axis=0), axis=1), 10.0, atol=1e-9)


def test_bending_cable_follows_the_platform_round_a_turn(bp) -> None:
    """After a 90 degree turn the cable lies along the platform's track, not across it."""
    platform = _turning_platform(bp)
    array = _mount(bp, platform, cable_segment_length_m=10.0)
    track = [np.asarray(platform.position, dtype=float).ravel()[:2]]

    for step in range(1, 81):  # the turn ends at 50 s
        platform.move(_T0 + timedelta(seconds=step))
        track.append(np.asarray(platform.position, dtype=float).ravel()[:2])

    # The platform has run 400 m, so the cable lies on the track it has just covered. It cuts
    # inside the 95 m radius turn by a few metres, where a rigid cable would cut straight across.
    track = np.array(track)
    distances = np.linalg.norm(
        array.cable_nodes[:, np.newaxis, :2] - track[np.newaxis], axis=2
    ).min(axis=1)
    assert distances.max() < 25.0


def test_bending_cable_brings_the_array_onto_the_new_course_sooner(bp) -> None:
    """A rigid 400 m cable is still swinging round when a bending one has settled."""
    errors = {}
    for name, segment in (("rigid", None), ("bending", 10.0)):
        platform = _turning_platform(bp)
        array = _mount(bp, platform, cable_segment_length_m=segment)
        for step in range(1, 171):  # 120 s after the turn ends
            platform.move(_T0 + timedelta(seconds=step))
        errors[name] = _course_error_deg(array, platform)

    assert errors["bending"] < 2.0
    assert errors["rigid"] > 10.0


def test_tow_cable_node_on_its_leader_uses_the_default_direction(bp) -> None:
    """A node that coincides with its leader falls back to the follower models' direction."""
    cable = bp.towedarray._TowCable(cable_length_m=8.0, num_links=2, array_depth_m=0.0)
    cable.nodes[0] = [10.0, 5.0, 0.0]

    cable.follow(StateVector([10.0, 5.0, 0.0]))

    np.testing.assert_allclose(cable.nodes[0], [14.0, 5.0, 0.0])
    np.testing.assert_allclose(cable.position.ravel(), [14.0, 5.0, 0.0])


def test_bending_cable_too_short_for_the_depth_is_rejected(bp) -> None:
    """The depth check applies to a bending cable as it does to a rigid one."""
    with pytest.raises(ValueError, match="too short"):
        _make_mounted(
            bp,
            cable_length_m=50.0,
            array_depth_m=100.0,
            cable_segment_length_m=10.0,
            platform_kwargs={"z": 0.0},
        )


def test_repr_contains_configuration_parameters(bp) -> None:
    """The repr should show the array's configuration."""
    _, array = _make_mounted(bp, num_sensors=4, cable_length_m=20.0)

    assert repr(array) == (
        "TowedArray(num_sensors=4, cable_length_m=20.0, sensor_spacing_m=5.0, array_depth_m=5.0)"
    )

"""Tests for Hydrophone and SensorArray.sensors."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.types.groundtruth import GroundTruthState

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

START = datetime(2024, 1, 1)


@pytest.fixture
def bp():
    """Import the real classes without leaking caching into other tests."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble.arrays import Hydrophone, SurveyedArray, TowedArray
    from bluepebble.platform import SonarPlatform

    yield SimpleNamespace(
        Hydrophone=Hydrophone,
        SonarPlatform=SonarPlatform,
        SurveyedArray=SurveyedArray,
        TowedArray=TowedArray,
    )
    restore_real_bluepebble_imports(snapshot)


def _platform(bp):
    """Return a platform moving east at 5 m/s from the origin."""
    return bp.SonarPlatform(
        states=GroundTruthState([0.0, 5.0, 0.0, 0.0, 0.0, 0.0], timestamp=START),
        position_mapping=[0, 2, 4],
        transition_models=[CombinedLinearGaussianTransitionModel([ConstantVelocity(0.0)] * 3)],
        transition_times=[timedelta(hours=1)],
    )


def _towed(bp):
    """Mount a three-sensor towed array and move the platform twice."""
    platform = _platform(bp)
    array = bp.TowedArray(
        num_sensors=3, cable_length_m=10.0, sensor_spacing_m=2.0, array_depth_m=0.0
    )
    platform.add_sensor(array)
    platform.move(START + timedelta(seconds=1))
    platform.move(START + timedelta(seconds=2))
    return array


def test_unattached_hydrophone_has_no_position_or_history(bp) -> None:
    """Before an array adopts it, a hydrophone has nothing to report."""
    hydrophone = bp.Hydrophone()

    assert hydrophone.position is None
    assert hydrophone.states == []
    assert hydrophone.state is None


def test_attaching_twice_raises(bp) -> None:
    """One hydrophone cannot be a sensor in two arrays."""
    array = _towed(bp)
    hydrophone = bp.Hydrophone()
    hydrophone._attach(array, 0)

    with pytest.raises(ValueError, match="already belongs"):
        hydrophone._attach(array, 1)


@pytest.mark.parametrize("index", [0, 2])
def test_position_is_its_column_of_the_array_state(bp, index) -> None:
    """The hydrophone's position is its column of the array's current state."""
    array = _towed(bp)
    hydrophone = bp.Hydrophone()
    hydrophone._attach(array, index)

    expected = array.array.state_vector[:, index]
    assert hydrophone.position.shape == (3, 1)
    np.testing.assert_array_equal(np.asarray(hydrophone.position).ravel(), expected)


def test_states_follow_the_towed_history(bp) -> None:
    """Each state is the sensor's position in the array's state at that timestamp."""
    array = _towed(bp)
    hydrophone = bp.Hydrophone()
    hydrophone._attach(array, 1)

    states = hydrophone.states

    assert [s.timestamp for s in states] == [START + timedelta(seconds=k) for k in range(3)]
    for state in states:
        expected = array.get_platform_state_at(state.timestamp).array.state_vector[:, 1]
        np.testing.assert_array_equal(np.asarray(state.state_vector).ravel(), expected)
    assert hydrophone.state.timestamp == states[-1].timestamp
    np.testing.assert_array_equal(hydrophone.state.state_vector, states[-1].state_vector)


def test_states_skip_timestamps_before_mounting(bp) -> None:
    """A towed array has no state before it was mounted, so neither do its sensors."""
    platform = _platform(bp)
    platform.move(START + timedelta(seconds=1))
    array = bp.TowedArray(
        num_sensors=2, cable_length_m=10.0, sensor_spacing_m=2.0, array_depth_m=0.0
    )
    platform.add_sensor(array)
    hydrophone = bp.Hydrophone()
    hydrophone._attach(array, 0)

    assert [s.timestamp for s in hydrophone.states] == [START + timedelta(seconds=1)]


def test_rigid_array_sensor_moves_with_the_platform(bp) -> None:
    """On a rigid array a sensor keeps its offset from the moving platform."""
    platform = _platform(bp)
    array = bp.SurveyedArray(sensor_offsets_m=np.array([[0.0, -4.0], [0.0, 0.0], [0.0, 0.0]]))
    platform.add_sensor(array)
    platform.move(START + timedelta(seconds=2))
    hydrophone = bp.Hydrophone()
    hydrophone._attach(array, 1)

    positions = [np.asarray(s.state_vector).ravel() for s in hydrophone.states]

    np.testing.assert_allclose(positions, [[-4.0, 0.0, 0.0], [6.0, 0.0, 0.0]], atol=1e-9)


def test_array_sensors_are_attached_hydrophones(bp) -> None:
    """An array has one hydrophone per sensor, and the same list on every access."""
    array = _towed(bp)

    sensors = array.sensors

    assert len(sensors) == array.num_sensors
    assert all(isinstance(sensor, bp.Hydrophone) for sensor in sensors)
    assert array.sensors is sensors


@pytest.mark.parametrize("array_type", ["towed", "surveyed"])
def test_array_sensor_positions_are_the_array_state_columns(bp, array_type) -> None:
    """Sensor i of any array sits at column i of the array's state."""
    if array_type == "towed":
        array = _towed(bp)
    else:
        platform = _platform(bp)
        offsets = np.array([[0.0, -4.0, -8.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]])
        array = bp.SurveyedArray(sensor_offsets_m=offsets)
        platform.add_sensor(array)

    positions = np.hstack([sensor.position for sensor in array.sensors])

    np.testing.assert_array_equal(positions, array.array.state_vector)

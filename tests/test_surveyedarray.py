"""Tests for SurveyedArray."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.platform.base import FixedPlatform
from stonesoup.types.state import State

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

START = datetime(1996, 5, 10, 23, 40)
PLATFORM_POSITION = np.array([100.0, 200.0, -200.0])


@pytest.fixture
def bp():
    """Import the real classes without leaking caching into other tests."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble.arrays import SurveyedArray
    from bluepebble.models.environment import Constant
    from bluepebble.platform import SonarPlatform
    from bluepebble.plotter import plot_world
    from bluepebble.sigproc import SteeringCalculator

    yield SimpleNamespace(
        Constant=Constant,
        SonarPlatform=SonarPlatform,
        SteeringCalculator=SteeringCalculator,
        SurveyedArray=SurveyedArray,
        plot_world=plot_world,
    )
    restore_real_bluepebble_imports(snapshot)


def _bowed_offsets(num_sensors=8, spacing=5.0):
    """Return a line of sensors running north-east, bowed sideways and sagging mid-way."""
    along = np.arange(num_sensors) * spacing
    bow = 2.0 * np.sin(np.pi * along / along[-1])
    east = (along - bow) / np.sqrt(2.0)
    north = (along + bow) / np.sqrt(2.0)
    height = -0.5 * np.sin(np.pi * along / along[-1])
    return np.vstack([east, north, height])


def _mounted(bp, offsets=None, **kwargs):
    """Mount a surveyed array on a fixed platform at PLATFORM_POSITION."""
    x, y, z = PLATFORM_POSITION
    platform = FixedPlatform(
        states=[State([x, 0.0, y, 0.0, z, 0.0], timestamp=START)],
        position_mapping=[0, 2, 4],
    )
    array = bp.SurveyedArray(
        sensor_offsets_m=_bowed_offsets() if offsets is None else offsets, **kwargs
    )
    platform.add_sensor(array)
    return array


def test_sensors_sit_at_their_surveyed_positions(bp) -> None:
    """On a fixed platform each sensor is at the platform position plus its offset."""
    offsets = _bowed_offsets()
    state = _mounted(bp, offsets).get_platform_state_at(START)

    np.testing.assert_allclose(state.array.state_vector, PLATFORM_POSITION[:, None] + offsets)
    np.testing.assert_allclose(np.ravel(state.array.ref_state_vector), PLATFORM_POSITION)
    assert state.array.num_sensors == offsets.shape[1]


def test_default_axis_runs_from_the_last_sensor_towards_sensor_0(bp) -> None:
    """Without axis_azimuth_rad, the axis points from the last sensor towards sensor 0."""
    # The sensors run north-east from sensor 0, so the axis points south-west.
    state = _mounted(bp).get_platform_state_at(START)

    assert state.array.axis_azimuth_rad == pytest.approx(-3 * np.pi / 4)
    assert float(np.ravel(state.array.axis)[2]) == 0.0


def test_axis_azimuth_overrides_the_default(bp) -> None:
    """A stated axis is used as given."""
    state = _mounted(bp, axis_azimuth_rad=1.0).get_platform_state_at(START)

    assert state.array.axis_azimuth_rad == pytest.approx(1.0)


@pytest.mark.parametrize(
    "offsets",
    [np.zeros((3, 1)), np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -10.0]])],
    ids=["single sensor", "vertical line"],
)
def test_no_horizontal_line_means_no_axis(bp, offsets) -> None:
    """A single sensor or a vertical line has no axis to steer from."""
    assert _mounted(bp, offsets).get_platform_state_at(START).array.axis is None


def test_fixed_platform_answers_for_any_timestamp(bp) -> None:
    """The geometry is fixed, so a state comes back without moving the platform there."""
    array = _mounted(bp)
    later = START + timedelta(seconds=1234.5)

    state = array.get_platform_state_at(later)

    assert state.timestamp == later
    assert state.host.state.timestamp == later
    np.testing.assert_array_equal(
        state.array.state_vector, array.get_platform_state_at(START).array.state_vector
    )


def test_moving_platform_needs_a_recorded_state(bp) -> None:
    """On a moving platform it behaves like any rigid array."""
    transition = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(0.0), ConstantVelocity(0.0), ConstantVelocity(0.0)]
    )
    platform = bp.SonarPlatform(
        states=[State([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], timestamp=START)],
        position_mapping=[0, 2, 4],
        transition_models=[transition],
        transition_times=[timedelta(hours=1)],
    )
    array = bp.SurveyedArray(sensor_offsets_m=np.array([[0.0, 10.0], [0.0, 0.0], [0.0, 0.0]]))
    platform.add_sensor(array)

    assert array.get_platform_state_at(START + timedelta(seconds=1)) is None
    # Heading north, so the array's +x (forward) points along +y.
    sensors = array.get_platform_state_at(START).array.state_vector
    np.testing.assert_allclose(sensors[:, 1], [0.0, 10.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    ("offsets", "match"),
    [
        (np.zeros((2, 4)), "shape"),
        (np.zeros((3, 0)), "shape"),
        (np.array([[0.0, np.nan], [0.0, 0.0], [0.0, 0.0]]), "finite"),
    ],
)
def test_rejects_bad_offsets(bp, offsets, match) -> None:
    """Offsets must be a finite (3, num_sensors) array."""
    with pytest.raises(ValueError, match=match):
        bp.SurveyedArray(sensor_offsets_m=offsets)


def test_platform_history_is_one_state_per_platform_state(bp) -> None:
    """plot_world can draw a fixed array from its history."""
    array = _mounted(bp)

    assert [state.timestamp for state in array.platform_history] == [START]
    figure = bp.plot_world(truths=[], platform=array)
    assert len(figure.data) >= 1


def test_mirrored_steering_measures_from_the_axis(bp) -> None:
    """Array-frame steering starts its full-circle grid on the array axis."""
    state = _mounted(bp).get_platform_state_at(START)
    steering = bp.SteeringCalculator(
        ssp=bp.Constant(speed=1500.0),
        steering_sector_rad=(-np.pi, np.pi),
        num_beams=720,
        frame="array",
        mirror_half_plane=True,
    )

    bearings = steering.steering_bearings(state)

    assert bearings.shape == (720,)
    assert steering.calculate(state).shape[1] == state.array.num_sensors
    # The grid starts opposite the axis (south-west), at north-east.
    assert bearings[0] == pytest.approx(np.pi / 4)

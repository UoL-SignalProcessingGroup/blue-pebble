"""Tests for ground-truth resampling and projection onto an array."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from stonesoup.platform.base import FixedPlatform
from stonesoup.types.array import StateVector
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
from stonesoup.types.state import State

from bluepebble.arrays import SurveyedArray
from bluepebble.reader.groundtruth import (
    bearing_ground_truth_path,
    interpolate_ground_truth,
    resample_ground_truth_path,
    true_bearings_deg,
)

START = datetime(1996, 5, 13, 11, 45, tzinfo=UTC)


def _at(*seconds: float) -> list[datetime]:
    """Return absolute times ``seconds`` after START."""
    return [START + timedelta(seconds=s) for s in seconds]


@pytest.fixture
def array():
    """Return a two-sensor east-west array on a fixed platform, centred on the origin."""
    platform = FixedPlatform(
        states=[State([0.0, 0.0, 0.0, 0.0, -200.0, 0.0], timestamp=START)],
        position_mapping=[0, 2, 4],
    )
    surveyed = SurveyedArray(sensor_offsets_m=np.array([[-10.0, 10.0], [0.0, 0.0], [0.0, 0.0]]))
    platform.add_sensor(surveyed)
    return surveyed


def _path(rows, metadata=None):
    """Build a path from ``(time_s, east, north, velocity_east, velocity_north)`` rows."""
    path = GroundTruthPath(
        [
            GroundTruthState(
                StateVector([east, velocity_east, north, velocity_north, 0.0, 0.0]),
                timestamp=START + timedelta(seconds=time_s),
            )
            for time_s, east, north, velocity_east, velocity_north in rows
        ]
    )
    path.metadata.update(metadata or {})
    return path


def _stationary(east, north, times_s=(0.0, 100.0), metadata=None):
    """Return a path holding one position over ``times_s``."""
    return _path([(t, east, north, 0.0, 0.0) for t in times_s], metadata)


class TestTrueBearings:
    """Bearings and ranges from the array to a ground-truth path."""

    @pytest.mark.parametrize(
        ("offset", "expected_bearing"),
        [
            ((0.0, 1000.0), 0.0),  # due north
            ((1000.0, 0.0), 90.0),  # due east
            ((0.0, -1000.0), 180.0),  # due south
            ((-1000.0, 0.0), 270.0),  # due west
        ],
    )
    def test_cardinal_bearings(self, array, offset, expected_bearing):
        """A contact due north of the array bears 000, due east bears 090."""
        bearing, _ = true_bearings_deg(array, _stationary(*offset), _at(50.0))
        assert float(bearing[0]) == pytest.approx(expected_bearing, abs=1e-6)

    def test_range_is_the_horizontal_distance(self, array):
        """Range is measured in the horizontal plane from the array centre."""
        _, distance = true_bearings_deg(array, _stationary(3000.0, 4000.0), _at(50.0))
        assert float(distance[0]) == pytest.approx(5000.0)

    def test_outside_the_track_span_is_nan(self, array):
        """Truth is reported as unknown rather than extrapolated."""
        path = _stationary(1000.0, 0.0, times_s=(20.0, 40.0))
        bearing, distance = true_bearings_deg(array, path, _at(0.0, 30.0, 90.0))
        assert np.isnan(bearing[0]) and np.isnan(distance[0])
        assert np.isfinite(bearing[1]) and np.isfinite(distance[1])
        assert np.isnan(bearing[2]) and np.isnan(distance[2])

    def test_bearings_interpolate_between_states(self, array):
        """A vessel moving between states gives a smoothly changing bearing."""
        path = _path([(0.0, 1000.0, -1000.0, 0.0, 20.0), (100.0, 1000.0, 1000.0, 0.0, 20.0)])
        bearing, _ = true_bearings_deg(array, path, _at(0.0, 50.0, 100.0))
        assert bearing == pytest.approx([135.0, 90.0, 45.0])

    def test_times_without_an_array_state_are_nan(self):
        """An array that cannot say where it was gives no bearing."""
        unknown = SimpleNamespace(get_platform_state_at=lambda timestamp: None)
        bearing, distance = true_bearings_deg(unknown, _stationary(1000.0, 0.0), _at(50.0))
        assert np.isnan(bearing[0]) and np.isnan(distance[0])


class TestBearingGroundTruthPath:
    """Reduction of a Cartesian path to the bearing series a BTR overlays."""

    def test_states_carry_a_single_azimuth(self, array):
        """Each state holds one steering-grid azimuth in radians, at the requested time."""
        times = _at(25.0, 50.0)
        bearing_path = bearing_ground_truth_path(array, _stationary(1000.0, 0.0), times)
        assert [state.timestamp for state in bearing_path.states] == times
        for state in bearing_path.states:
            assert state.state_vector.size == 1
            # Due east is azimuth zero on the steering grid.
            assert float(state.state_vector[0]) == pytest.approx(0.0, abs=1e-9)

    def test_unknown_samples_are_dropped(self, array):
        """Times outside the truth span leave a gap rather than a fabricated point."""
        path = _stationary(1000.0, 0.0, times_s=(40.0, 60.0))
        bearing_path = bearing_ground_truth_path(array, path, _at(0.0, 50.0, 100.0))
        assert len(bearing_path.states) == 1

    def test_metadata_survives_the_reduction(self, array):
        """The source's label is kept so the overlay can be named."""
        path = _stationary(1000.0, 0.0, metadata={"label": "R/V Sproul"})
        bearing_path = bearing_ground_truth_path(array, path, _at(50.0))
        assert bearing_path.metadata["label"] == "R/V Sproul"


class TestInterpolation:
    """Interpolating a sparse track."""

    def test_straight_track_matches_linear(self):
        """Constant velocity needs no curve."""
        path = _path([(0.0, 0.0, 0.0, 5.0, 0.0), (20.0, 100.0, 0.0, 5.0, 0.0)])
        east, north, velocity_east, _ = interpolate_ground_truth(
            path, np.array([5.0, 10.0]), START
        )
        assert east == pytest.approx([25.0, 50.0])
        assert north == pytest.approx([0.0, 0.0])
        assert velocity_east == pytest.approx([5.0, 5.0])

    def test_turn_follows_reported_velocities(self):
        """A 90 degree turn bulges out of the chord, towards where the vessel went."""
        path = _path([(0.0, 0.0, 0.0, 10.0, 0.0), (20.0, 141.0, 141.0, 0.0, 10.0)])
        east, north, _, _ = interpolate_ground_truth(path, np.array([10.0]), START)
        assert east[0] > north[0]

    def test_inconsistent_velocity_falls_back_to_linear(self):
        """A stale course must not swing the track wide."""
        path = _path([(0.0, 0.0, 0.0, 0.0, 50.0), (20.0, 100.0, 0.0, 0.0, -50.0)])
        east, north, _, _ = interpolate_ground_truth(path, np.array([10.0]), START)
        assert east[0] == pytest.approx(50.0)
        assert north[0] == pytest.approx(0.0)

    def test_outside_span_is_nan_unless_extrapolating(self):
        """Dead reckoning only reaches as far as asked."""
        path = _path([(0.0, 0.0, 0.0, 5.0, 0.0), (20.0, 100.0, 0.0, 5.0, 0.0)])
        east, *_ = interpolate_ground_truth(path, np.array([-5.0, 25.0, 50.0]), START)
        assert np.all(np.isnan(east))
        east, *_ = interpolate_ground_truth(
            path, np.array([-5.0, 25.0, 50.0]), START, max_extrapolation_s=10.0
        )
        assert east[:2] == pytest.approx([-25.0, 125.0])
        assert np.isnan(east[2])

    def test_aft_offset_trails_the_direction_of_travel(self):
        """A moving source behind its antenna trails it; a stopped one has no aft."""
        path = _path([(0.0, 0.0, 0.0, 5.0, 0.0), (20.0, 100.0, 0.0, 5.0, 0.0)])
        east, *_ = interpolate_ground_truth(path, np.array([10.0]), START, aft_offset_m=30.0)
        assert east[0] == pytest.approx(20.0)
        stopped = _path([(0.0, 0.0, 0.0, 0.0, 0.0), (20.0, 0.0, 0.0, 0.0, 0.0)])
        east, *_ = interpolate_ground_truth(stopped, np.array([10.0]), START, aft_offset_m=30.0)
        assert east[0] == pytest.approx(0.0)

    def test_empty_path_is_an_error(self):
        """There is nothing to interpolate in a path with no states."""
        with pytest.raises(ValueError, match="no states"):
            interpolate_ground_truth(GroundTruthPath([]), np.array([0.0]), START)

    def test_resample_puts_depth_below_the_surface(self):
        """Resampled states hold z = -depth, with the mapping and metadata to drive a model."""
        path = _path([(0.0, 0.0, 0.0, 5.0, 0.0), (20.0, 100.0, 0.0, 5.0, 0.0)])
        path.metadata["label"] = "J-15 deep source"
        resampled = resample_ground_truth_path(
            path, np.array([-5.0, 5.0, 10.0]), START, depth_m=54.0
        )
        assert len(resampled.states) == 2
        state = resampled.states[0]
        assert state.timestamp == START + timedelta(seconds=5.0)
        assert float(state.state_vector[4]) == pytest.approx(-54.0)
        assert state.metadata["position_mapping"] == [0, 2, 4]
        assert resampled.metadata["label"] == "J-15 deep source"

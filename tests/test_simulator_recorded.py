"""Tests for RecordedPassiveSonarArraySimulator, which plays a recording back."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from stonesoup.platform.base import FixedPlatform
from stonesoup.types.state import State

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

START = datetime(1996, 5, 10, 23, 40, tzinfo=UTC)
FS = 2000.0
C = 1500.0
TONE_HZ = 400.0
SPACING_M = 1.5
SOURCE_AZIMUTH_RAD = np.deg2rad(60.0)


@pytest.fixture
def bp():
    """Import the real classes without leaking caching into other tests."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble.arrays import SurveyedArray
    from bluepebble.detector import BandDetector, CACFARDetector, MultibandPassiveSonarDetector
    from bluepebble.models.environment import Constant
    from bluepebble.reader import ArraySonarRecording
    from bluepebble.signal import WhiteNoiseSignal
    from bluepebble.sigproc import (
        FULL_CIRCLE,
        DelayAndSumBeamformer,
        FrequencyBand,
        SteeringCalculator,
    )
    from bluepebble.simulator import RecordedPassiveSonarArraySimulator

    yield SimpleNamespace(
        ArraySonarRecording=ArraySonarRecording,
        BandDetector=BandDetector,
        CACFARDetector=CACFARDetector,
        Constant=Constant,
        DelayAndSumBeamformer=DelayAndSumBeamformer,
        FULL_CIRCLE=FULL_CIRCLE,
        FrequencyBand=FrequencyBand,
        MultibandPassiveSonarDetector=MultibandPassiveSonarDetector,
        RecordedPassiveSonarArraySimulator=RecordedPassiveSonarArraySimulator,
        SteeringCalculator=SteeringCalculator,
        SurveyedArray=SurveyedArray,
        WhiteNoiseSignal=WhiteNoiseSignal,
    )
    restore_real_bluepebble_imports(snapshot)


class _StubRecording:
    """A recording whose samples encode where they were read from.

    Channel ``k`` read from ``offset_s`` holds ``offset_s + k`` throughout.
    """

    def __init__(self, num_channels=4, sample_rate_hz=1000.0, duration_s=20.0):
        self.num_channels = num_channels
        self.sample_rate_hz = sample_rate_hz
        self.duration_s = duration_s
        self.start_time = START

    def read_seconds(self, offset_s, duration_s):
        """Return a block whose value encodes the offset and the channel."""
        num_samples = int(round(duration_s * self.sample_rate_hz))
        column = np.arange(self.num_channels, dtype=np.float64)[:, None]
        return np.full((self.num_channels, num_samples), offset_s) + column


def _array(bp, num_sensors=4):
    """Mount a line of sensors running east on a fixed platform at the origin."""
    platform = FixedPlatform(
        states=[State([0.0, 0.0, 0.0, 0.0, -100.0, 0.0], timestamp=START)],
        position_mapping=[0, 2, 4],
    )
    offsets = np.zeros((3, num_sensors))
    offsets[0] = SPACING_M * np.arange(num_sensors)
    array = bp.SurveyedArray(sensor_offsets_m=offsets)
    platform.add_sensor(array)
    return array


def _simulator(bp, recording=None, num_sensors=4, **kwargs):
    """Play a stub recording back through an array of matching size."""
    return bp.RecordedPassiveSonarArraySimulator(
        recording=_StubRecording() if recording is None else recording,
        array=_array(bp, num_sensors),
        **kwargs,
    )


def _plane_wave(num_sensors, duration_s, noise_std=0.0, seed=0):
    """Return a tone arriving from SOURCE_AZIMUTH_RAD across the east-running line."""
    times = np.arange(int(round(duration_s * FS))) / FS
    east = SPACING_M * np.arange(num_sensors)
    # A sensor further towards the source hears the wavefront earlier.
    lead_s = east * np.cos(SOURCE_AZIMUTH_RAD) / C
    signals = np.cos(2 * np.pi * TONE_HZ * (times[None, :] + lead_s[:, None]))
    rng = np.random.default_rng(seed)
    return signals + noise_std * rng.standard_normal(signals.shape)


def _angle_to_source_deg(bearing_rad):
    """Return how far a bearing is from the source or its mirror image across the line."""
    # A straight line array cannot tell the source from its mirror image across the line.
    candidates = np.array([SOURCE_AZIMUTH_RAD, -SOURCE_AZIMUTH_RAD])
    differences = np.angle(np.exp(1j * (bearing_rad - candidates)))
    return float(np.rad2deg(np.min(np.abs(differences))))


class TestSnapshots:
    """How the recording is cut into snapshots."""

    def test_only_whole_snapshots_are_played(self, bp) -> None:
        """A partial snapshot at the end is dropped, not integrated short."""
        simulator = _simulator(bp, _StubRecording(duration_s=10.5), snapshot_duration_s=2.0)
        assert len(simulator) == 5

    def test_a_recording_of_exactly_n_snapshots_plays_n(self, bp) -> None:
        """Rounding in the duration does not lose the last snapshot."""
        simulator = _simulator(bp, _StubRecording(duration_s=0.3), snapshot_duration_s=0.1)
        assert len(simulator) == 3

    def test_overlapping_snapshots_step_by_the_interval(self, bp) -> None:
        """Snapshots start every interval, not every duration."""
        simulator = _simulator(
            bp, _StubRecording(duration_s=10.0), snapshot_duration_s=4.0, snapshot_interval_s=1.0
        )
        np.testing.assert_allclose(simulator.snapshot_times_s(), np.arange(7.0))

    def test_start_offset_skips_the_beginning(self, bp) -> None:
        """Playback can start part-way into the recording."""
        simulator = _simulator(bp, snapshot_duration_s=5.0, start_offset_s=10.0)
        np.testing.assert_allclose(simulator.snapshot_times_s(), [10.0, 15.0])

    def test_num_snapshots_caps_the_playback(self, bp) -> None:
        """An explicit count shortens a longer recording."""
        simulator = _simulator(bp, snapshot_duration_s=1.0, num_snapshots=3)
        assert len(simulator) == 3

    def test_timestamps_sit_at_snapshot_centres(self, bp) -> None:
        """A snapshot is stamped at the centre of the time it integrates."""
        simulator = _simulator(bp, snapshot_duration_s=4.0)
        assert simulator.snapshot_timestamps()[0] == START + timedelta(seconds=2.0)

    def test_a_recording_shorter_than_a_snapshot_yields_nothing(self, bp) -> None:
        """No complete snapshot means no batches."""
        simulator = _simulator(bp, _StubRecording(duration_s=1.0), snapshot_duration_s=5.0)
        assert len(simulator) == 0
        assert list(simulator.sensor_data_gen()) == []


class TestSignals:
    """What each snapshot holds."""

    def test_batches_have_the_simulator_shape(self, bp) -> None:
        """Each batch is a timestamp and a one-element set, as a simulator yields."""
        simulator = _simulator(bp, _StubRecording(duration_s=6.0), snapshot_duration_s=2.0)
        batches = list(simulator.sensor_data_gen())

        assert [timestamp for timestamp, _ in batches] == simulator.snapshot_timestamps()
        for timestamp, sensor_set in batches:
            (data,) = sensor_set
            assert data.timestamp == timestamp
            assert data.raw_signals.shape == (4, 2000)
            # Nothing to beamform with, so nothing is beamformed or labelled.
            assert data.beamformed_data is None
            assert data.band_labels is None
            assert data.steering_bearings_rad is None

    def test_mean_is_removed_by_default(self, bp) -> None:
        """A constant offset on every channel is taken out."""
        signals = _simulator(bp, snapshot_duration_s=2.0).read_snapshot(0.0)
        np.testing.assert_allclose(signals, 0.0, atol=1e-12)

    def test_mean_removal_can_be_turned_off(self, bp) -> None:
        """With remove_mean off the samples come back as recorded."""
        signals = _simulator(bp, snapshot_duration_s=2.0, remove_mean=False).read_snapshot(2.0)
        np.testing.assert_allclose(signals[:, 0], [2.0, 3.0, 4.0, 5.0])

    def test_channels_select_a_subset_in_order(self, bp) -> None:
        """Only the selected channels are read, in the order given."""
        simulator = _simulator(
            bp,
            _StubRecording(num_channels=8),
            num_sensors=3,
            channels=[6, 0, 2],
            remove_mean=False,
        )
        assert simulator.num_channels == 3
        np.testing.assert_allclose(simulator.read_snapshot(0.0)[:, 0], [6.0, 0.0, 2.0])


class TestValidation:
    """Settings that cannot work fail when the simulator is built."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"snapshot_duration_s": 0.0}, "snapshot_duration_s must be positive"),
            ({"snapshot_interval_s": -1.0}, "snapshot_interval_s must be positive"),
            ({"start_offset_s": -5.0}, "start_offset_s must be non-negative"),
            ({"num_snapshots": -1}, "num_snapshots must be non-negative"),
            ({"channels": [0, 99, 1, 2]}, "outside the recording"),
        ],
    )
    def test_bad_snapshot_settings_are_rejected(self, bp, kwargs, match) -> None:
        """Each setting is checked against the recording."""
        with pytest.raises(ValueError, match=match):
            _simulator(bp, **kwargs)

    def test_array_must_match_the_channels(self, bp) -> None:
        """An array with a different sensor count is a configuration error."""
        with pytest.raises(ValueError, match="array has 4 sensors but 2 channels"):
            _simulator(bp, channels=[0, 1])

    def test_noise_model_is_rejected(self, bp) -> None:
        """A recording already holds its noise."""
        noise = bp.WhiteNoiseSignal(sampling_rate_hz=1000.0, duration_s=1.0, amplitude_upa=1.0)
        with pytest.raises(TypeError, match="noise_model"):
            _simulator(bp, noise_model=noise)

    def test_recording_must_be_a_sonar_recording(self, bp) -> None:
        """Anything without the recording interface is refused."""
        with pytest.raises(TypeError, match="SonarRecording"):
            _simulator(bp, recording=np.zeros((4, 100)))

    def test_beamformer_must_share_the_sampling_rate(self, bp) -> None:
        """Steering at the wrong sampling rate would point the beams wrongly."""
        beamformer = bp.DelayAndSumBeamformer(sampling_rate_hz=2000.0, domain="broadband_power")
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            _simulator(bp, beamformer=beamformer)

    def test_beamformer_must_expect_passband_data(self, bp) -> None:
        """A recording is real, so a beamformer set up for a carrier is refused."""
        beamformer = bp.DelayAndSumBeamformer(
            sampling_rate_hz=1000.0, domain="broadband_power", f0=100.0
        )
        with pytest.raises(ValueError, match="f0"):
            _simulator(bp, beamformer=beamformer)


class TestPlayback:
    """A plane wave played back through the full processing chain."""

    def _chain(self, bp, signals, band=None):
        """Return a simulator that beamforms a recorded plane wave."""
        steering = bp.SteeringCalculator(
            ssp=bp.Constant(speed=C),
            steering_sector_rad=bp.FULL_CIRCLE,
            num_beams=360,
            frame="world",
        )
        beamformer = bp.DelayAndSumBeamformer(
            sampling_rate_hz=FS,
            domain="broadband_power",
            nfft=256,
            overlap=128,
            bands=None if band is None else [band],
        )
        return bp.RecordedPassiveSonarArraySimulator(
            recording=bp.ArraySonarRecording(signals, FS, START),
            array=_array(bp, signals.shape[0]),
            beamformer=beamformer,
            steering_calculator=steering,
            snapshot_duration_s=1.0,
        )

    def test_beam_power_peaks_at_the_source(self, bp) -> None:
        """The loudest beam points at the source, with each beam's bearing attached."""
        simulator = self._chain(bp, _plane_wave(8, duration_s=2.0))
        _, sensor_set = next(iter(simulator.sensor_data_gen()))
        (data,) = sensor_set

        power = np.asarray(data.beamformed_data).mean(axis=-1)
        assert data.steering_bearings_rad.shape == power.shape == (360,)
        assert _angle_to_source_deg(data.steering_bearings_rad[np.argmax(power)]) < 2.0

    def test_detector_finds_the_source_on_every_snapshot(self, bp) -> None:
        """A multiband detector runs on the playback as it would on a simulation."""
        band = bp.FrequencyBand(label="tone", fmin=300.0, fmax=500.0)
        simulator = self._chain(bp, _plane_wave(8, duration_s=4.0, noise_std=0.5), band)
        detector = bp.MultibandPassiveSonarDetector(
            band_detectors={
                "tone": bp.BandDetector(
                    detector=bp.CACFARDetector(
                        num_guard_cells=8, num_training_cells=32, threshold_factor=6.0
                    )
                )
            },
            sensor_data_gen=simulator.sensor_data_gen(),
        )

        steps = list(detector)

        assert [timestamp for timestamp, _ in steps] == simulator.snapshot_timestamps()
        for _, detections in steps:
            bearings = [float(detection.state_vector[0]) for detection in detections]
            assert any(_angle_to_source_deg(bearing) < 2.0 for bearing in bearings)
        assert detector.reported_snr_history["tone"].shape == (4, 360)
        assert detector.steering_bearings_history.shape == (4, 360)

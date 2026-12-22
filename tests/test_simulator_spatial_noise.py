"""Spatially correlated ambient noise through every simulator that takes a noise model."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

FS = 2000
SOUND_SPEED = 1500.0
PSD = 2.0
BAND_HZ = (100.0, 900.0)
STEP_S = 4.0
NUM_STEPS = 4
START = datetime(2026, 1, 1)


@pytest.fixture(scope="module")
def bp():
    """Import the real package in isolation."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble import signal, simulator
    from bluepebble.models.environment import Constant
    from bluepebble.models.propagation import SphericalAcousticPropagationModel
    from bluepebble.sigproc import DelayAndSumBeamformer, SteeringCalculator

    yield SimpleNamespace(
        signal=signal,
        simulator=simulator,
        beamformer=DelayAndSumBeamformer,
        steering=SteeringCalculator,
        ssp=Constant(speed=SOUND_SPEED),
        propagation=SphericalAcousticPropagationModel(
            ssp=Constant(speed=SOUND_SPEED), attenuation_factor=0.0
        ),
    )
    restore_real_bluepebble_imports(snapshot)


class _LineArray:
    """A two-sensor array whose spacing depends on time."""

    num_sensors = 2

    def __init__(self, spacing_at) -> None:
        """Record states at each step and at each step's centre."""
        self.spacing_at = spacing_at
        self.times = [START + timedelta(seconds=STEP_S * step) for step in range(NUM_STEPS)]
        self.movement_controller = SimpleNamespace(
            states=[SimpleNamespace(timestamp=time) for time in self.times]
        )

    def get_platform_state_at(self, timestamp):
        """Return the geometry at a time, along y so that axis order matters."""
        spacing = self.spacing_at((timestamp - START).total_seconds())
        positions = np.array([[5.0, 5.0], [0.0, spacing], [30.0, 30.0]])
        return SimpleNamespace(
            array=SimpleNamespace(
                num_sensors=2, state_vector=positions, ref_state_vector=positions[:, [0]]
            )
        )


def _noise(bp, **overrides):
    kwargs = dict(
        sampling_rate_hz=FS,
        duration_s=STEP_S,
        field=bp.signal.IsotropicNoiseField(),
        frequencies_hz=np.array(BAND_HZ),
        psd=np.full(2, PSD),
        sound_speed_mps=SOUND_SPEED,
        seed=5,
    )
    kwargs.update(overrides)
    return bp.signal.SpatialNoiseSignal(**kwargs)


def _source(bp):
    """Return a source model, which the passive simulators need even with no targets."""
    return bp.signal.SpectrumLevelSignal(
        duration_s=STEP_S * NUM_STEPS, sampling_rate_hz=FS, level_db=100.0, seed=1
    )


def _simulator(bp, name: str, array, noise_model):
    common = dict(array=array, noise_model=noise_model, propagation_model=bp.propagation)
    if name == "active":
        return bp.simulator.ActiveSonarSimulator(
            **common,
            signal=bp.signal.CWSignal(
                duration_s=0.1, sampling_rate_hz=FS, frequency_hz=500.0, source_level_db=100.0
            ),
            scattering_models=[],
            listen_duration_s=STEP_S,
        )
    if name == "channel_filter":
        return bp.simulator.ContinuousChannelFilterPassiveSonarArraySimulator(
            **common,
            signal_models=[_source(bp)],
            start_time=START,
            duration_s=STEP_S * NUM_STEPS,
            snapshot_duration_s=STEP_S,
        )
    simulator_class = {
        "discrete": bp.simulator.DiscretePassiveSonarArraySimulator,
        "stft": bp.simulator.ContinuousSTFTPassiveSonarArraySimulator,
        "fractional_delay": (bp.simulator.ContinuousFractionalDelayPassiveSonarArraySimulator),
    }[name]
    return simulator_class(**common, signal_models=[_source(bp)])


def _snapshots(simulator) -> list[np.ndarray]:
    """Return each snapshot's sensor signals."""
    snapshots = []
    for _, data in simulator.sensor_data_gen():
        (item,) = data
        signals = getattr(item, "raw_signals", None)
        snapshots.append(np.asarray(item.received_waveform if signals is None else signals))
    return snapshots


def _coherence(x: np.ndarray, low_hz: float, high_hz: float) -> float:
    spectrum = np.fft.fft(x, axis=1)
    frequencies = np.fft.fftfreq(x.shape[1], 1.0 / FS)
    inside = (frequencies >= low_hz) & (frequencies <= high_hz)
    cross = spectrum[:, inside] @ spectrum[:, inside].conj().T
    return float((cross[0, 1] / np.sqrt(cross[0, 0] * cross[1, 1])).real)


@pytest.mark.parametrize(
    "name", ["discrete", "stft", "fractional_delay", "active", "channel_filter"]
)
def test_noise_has_its_level_and_follows_the_array(bp, name) -> None:
    """Noise keeps its level while its coherence follows a spacing that changes mid-run."""
    # At 200 Hz these spacings give coherences of 0.94 and -0.21.
    halfway = STEP_S * NUM_STEPS / 2
    array = _LineArray(lambda time_s: 0.75 if time_s < halfway else 5.25)
    snapshots = _snapshots(_simulator(bp, name, array, _noise(bp)))
    assert len(snapshots) == NUM_STEPS

    power = np.mean(np.abs(np.concatenate(snapshots, axis=1)) ** 2, axis=1)
    np.testing.assert_allclose(power, PSD * (BAND_HZ[1] - BAND_HZ[0]), rtol=0.04)
    for snapshot, spacing in ((snapshots[0], 0.75), (snapshots[-1], 5.25)):
        expected = np.sinc(2.0 * 200.0 * spacing / SOUND_SPEED)
        assert _coherence(snapshot, 180.0, 220.0) == pytest.approx(expected, abs=0.2)


class _TurningArray(_LineArray):
    """A 24-sensor line along +x that lies along +y in the second half of the run."""

    num_sensors = 24

    def get_platform_state_at(self, timestamp):
        """Return the line at its heading for this time."""
        along = -0.9 * np.arange(self.num_sensors)
        turned = (timestamp - START).total_seconds() >= STEP_S * NUM_STEPS / 2
        x, y = (0.0 * along, along) if turned else (along, 0.0 * along)
        positions = np.stack([x, y, np.full(self.num_sensors, -30.0)])
        return SimpleNamespace(
            array=SimpleNamespace(
                num_sensors=self.num_sensors,
                state_vector=positions,
                ref_state_vector=positions[:, [0]],
            )
        )


@pytest.mark.parametrize("name", ["discrete", "channel_filter"])
def test_lobe_stays_at_its_world_bearing_as_the_array_turns(bp, name) -> None:
    """The beamformed peak is at the lobe's azimuth before and after a 90 degree turn."""
    azimuth = np.deg2rad(40.0)
    lobe = bp.signal.NoiseLobe(azimuth_rad=azimuth, half_power_width_rad=np.deg2rad(5.0))
    field = bp.signal.DirectionalNoiseField(lobes=[lobe], isotropic_fraction=0.2)
    simulator = _simulator(bp, name, _TurningArray(None), _noise(bp, field=field))
    # 40 degrees is in this quadrant, and neither heading's mirror image of it is.
    simulator.steering_calculator = bp.steering(
        ssp=bp.ssp, steering_sector_rad=(0.0, np.pi / 2), num_beams=91, frame="world"
    )
    simulator.beamformer = bp.beamformer(sampling_rate_hz=FS, domain="frequency")
    peaks = []
    for _, data in simulator.sensor_data_gen():
        (item,) = data
        power = np.mean(np.abs(item.beamformed_data) ** 2, axis=1)
        peaks.append(np.rad2deg(item.steering_bearings_rad[np.argmax(power)]))
    assert len(peaks) == NUM_STEPS
    np.testing.assert_allclose([peaks[0], peaks[-1]], 40.0, atol=1.5)


def test_run_shorter_than_a_snapshot_still_has_noise(bp) -> None:
    """The channel-filter simulator renders noise when no whole snapshot fits."""
    simulator = _simulator(bp, "channel_filter", _LineArray(lambda _: 1.0), _noise(bp))
    simulator.duration_s = 1.0
    rendered = simulator.render()
    assert rendered.shape == (2, FS)
    assert np.mean(np.abs(rendered) ** 2) == pytest.approx(PSD * 800.0, rel=0.15)


def test_baseband_simulator_places_the_noise_about_its_carrier(bp) -> None:
    """At baseband the noise model gets the carrier, so its spectrum is centred on 0 Hz."""
    array = _LineArray(lambda _: 0.1)
    noise = _noise(bp, frequencies_hz=np.array([4900.0, 5200.0]))
    simulator = bp.simulator.ActiveSonarSimulator(
        array=array,
        noise_model=noise,
        propagation_model=bp.propagation,
        signal=bp.signal.CWSignal(
            duration_s=0.1,
            sampling_rate_hz=FS,
            frequency_hz=5000.0,
            source_level_db=100.0,
            baseband=True,
        ),
        scattering_models=[],
        listen_duration_s=STEP_S,
    )
    snapshot = _snapshots(simulator)[0]
    power = np.abs(np.fft.fft(snapshot, axis=1)) ** 2
    frequencies = np.fft.fftfreq(snapshot.shape[1], 1.0 / FS)
    occupied = power[0] > 1e-9 * power[0].max()
    assert frequencies[occupied].min() == pytest.approx(-100.0, abs=1.0)
    assert frequencies[occupied].max() == pytest.approx(200.0, abs=1.0)


def test_noise_that_needs_positions_needs_a_timestamp(bp) -> None:
    """Asking for it without a time is an error rather than a guess."""
    simulator = _simulator(bp, "discrete", _LineArray(lambda _: 1.0), _noise(bp))
    with pytest.raises(ValueError, match="needs a timestamp"):
        simulator._generate_noise(2, 100)

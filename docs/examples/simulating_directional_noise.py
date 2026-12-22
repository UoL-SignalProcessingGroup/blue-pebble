"""
============================
Simulating Directional Noise
============================

Ambient noise in the sea is not independent between sensors, and it is often stronger from some
directions than others. This example compares beamformer output under different noise types:

- **Independent**: :class:`~bluepebble.signal.WhiteNoiseSignal`, unrelated from sensor to sensor.
- **Isotropic**: arriving equally from every direction, so nearby sensors hear similar noise.
- **Directional**: mostly from a lobe about one bearing, such as a distant shipping lane.

Two equally quiet targets are present throughout. One is well clear of the lobe and the other is
inside it.
"""  # noqa: D205, D212, D400, D415
# sphinx_gallery_thumbnail_path = "_static/thumbnails/simulating_directional_noise.png"

# %%
# Imports
# -------

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState

import bluepebble
from bluepebble.arrays import SurveyedArray
from bluepebble.models.environment import Constant
from bluepebble.models.propagation import SphericalAcousticPropagationModel
from bluepebble.platform import SonarPlatform
from bluepebble.signal import (
    DirectionalNoiseField,
    IsotropicNoiseField,
    NoiseLobe,
    SpatialNoiseSignal,
    SpectrumLevelSignal,
    WhiteNoiseSignal,
)
from bluepebble.sigproc import PORT, DelayAndSumBeamformer, SteeringCalculator
from bluepebble.simulator import DiscretePassiveSonarArraySimulator

# %%
# Scenario
# --------
#
# A 32-sensor line array moves slowly along +x. Its sensors are 1 m apart, half a wavelength at
# 750 Hz. A line array cannot tell port from starboard, so only the port side is steered.

bluepebble.set_seed(3)
sampling_rate_hz = 2000
band_hz = (200.0, 700.0)
sound_speed_mps = 1500.0
num_scans = 30
times = [datetime(2026, 1, 1) + timedelta(seconds=scan) for scan in range(num_scans)]

platform = SonarPlatform(
    states=[GroundTruthState([0.0, 1.0, 0.0, 0.0, -50.0, 0.0], timestamp=times[0])],
    position_mapping=[0, 2, 4],
    transition_models=[CombinedLinearGaussianTransitionModel([ConstantVelocity(0.0)] * 3)],
    transition_times=[timedelta(seconds=num_scans)],
)
array = SurveyedArray(sensor_offsets_m=np.outer([1.0, 0.0, 0.0], -np.arange(32.0)))
platform.add_sensor(array)
for time in times[1:]:
    platform.move(time)

target_bearings_deg = (50.0, 110.0)
target_range_m = 3000.0
targets = [
    GroundTruthPath(
        [
            GroundTruthState(
                [
                    target_range_m * np.cos(np.radians(bearing)),
                    target_range_m * np.sin(np.radians(bearing)),
                    -50.0,
                ],
                timestamp=time,
                metadata={"position_mapping": [0, 1, 2]},
            )
            for time in times
        ]
    )
    for bearing in target_bearings_deg
]

# %%
# Noise with the same level and different directions
# --------------------------------------------------
#
# A :class:`~bluepebble.signal.SpatialNoiseSignal` combines a power spectral density (PSD) with a
# field, which says where the noise comes from. The simulator gives it the sensor positions at each
# scan. The field changes only how the sensors' noise is related, never its level. The lobe is
# 25 degrees wide between half-power points and holds 80% of the power.
#
# White noise spreads its power evenly over the sampling rate, so an amplitude of
# :math:`\sqrt{S f_s}` gives it the same density :math:`S`.

noise_psd = 10 ** (60 / 10)  # 60 dB re 1 µPa²/Hz


def spatial_noise(field):
    """Return noise with a flat spectrum over the band, spread over direction by a field."""
    return SpatialNoiseSignal(
        duration_s=1.0,
        sampling_rate_hz=sampling_rate_hz,
        field=field,
        frequencies_hz=np.array(band_hz),
        psd=np.full(2, noise_psd),
        sound_speed_mps=sound_speed_mps,
    )


lobe = NoiseLobe(azimuth_rad=np.radians(110.0), half_power_width_rad=np.radians(25.0))
noise_models = {
    "Independent": WhiteNoiseSignal(
        amplitude_upa=np.sqrt(noise_psd * sampling_rate_hz),
        duration_s=1.0,
        sampling_rate_hz=sampling_rate_hz,
    ),
    "Isotropic": spatial_noise(IsotropicNoiseField()),
    "Directional": spatial_noise(DirectionalNoiseField(lobes=[lobe], isotropic_fraction=0.2)),
}

# %%
# Coherence between sensors
# -------------------------
#
# Coherence is how closely two sensors' noise is related, from 0 to 1. For isotropic noise it is
# :math:`\operatorname{sinc}(2 f d / c)` at separation :math:`d`, which the generated noise
# follows. It first reaches zero at half a wavelength, so sensors closer than that share noise that
# beamforming cannot average away.

frequency_hz = 300.0
positions_m = np.outer(np.arange(32.0), [0.25, 0.0, 0.0])
noise = noise_models["Isotropic"].generate_at(positions_m, num_samples=200 * sampling_rate_hz)
spectrum = np.fft.fft(noise, axis=1)
near = np.abs(np.fft.fftfreq(noise.shape[1], 1 / sampling_rate_hz) - frequency_hz) < 5.0
cross_spectrum = spectrum[:, near] @ spectrum[:, near].conj().T
measured = (cross_spectrum[0] / np.sqrt(cross_spectrum[0, 0] * np.diag(cross_spectrum))).real

separation_m = np.linspace(0.0, positions_m[-1, 0], 300)
fig = go.Figure()
fig.add_scatter(
    x=separation_m,
    y=np.sinc(2 * frequency_hz * separation_m / sound_speed_mps),
    mode="lines",
    name="Theory",
)
fig.add_scatter(x=positions_m[:, 0], y=measured, mode="markers", name="Generated noise")
fig.update_layout(
    template="plotly_white",
    autosize=True,
    width=800,
    height=400,
    title=f"Isotropic noise coherence at {frequency_hz:.0f} Hz",
    xaxis_title="Sensor separation (m)",
    yaxis_title="Coherence",
)
fig.show()

# %%
# Beam power
# ----------
#
# Each noise model runs through the same scenario, and beam power is averaged over the scans.

steering = SteeringCalculator(
    ssp=Constant(speed=sound_speed_mps), steering_sector_rad=PORT, num_beams=181
)
beamformer = DelayAndSumBeamformer(
    sampling_rate_hz=sampling_rate_hz,
    domain="broadband_power",
    nfft=256,
    overlap=128,
    fmin=band_hz[0],
    fmax=band_hz[1],
)


def mean_beam_power_db(noise_model):
    """Return each beam's bearing in degrees and its scan-averaged power in dB."""
    simulator = DiscretePassiveSonarArraySimulator(
        array=array,
        propagation_model=SphericalAcousticPropagationModel(
            ssp=Constant(speed=sound_speed_mps), attenuation_factor=0.0
        ),
        signal_models=[
            SpectrumLevelSignal(
                duration_s=float(num_scans),
                sampling_rate_hz=sampling_rate_hz,
                level_db=115.0,
                band_hz=band_hz,
                seed=seed,
            )
            for seed in range(len(targets))
        ],
        ground_truth_paths=targets,
        noise_model=noise_model,
        beamformer=beamformer,
        steering_calculator=steering,
    )
    scans = [next(iter(data)) for _, data in simulator.sensor_data_gen()]
    power = np.mean([np.mean(scan.beamformed_data, axis=-1) for scan in scans], axis=0)
    # Bearings are wrapped to [-180, 180), so the last beam, at 180, comes back as -180.
    return np.degrees(scans[0].steering_bearings_rad) % 360, 10 * np.log10(power)


beam_power_db = {name: mean_beam_power_db(model) for name, model in noise_models.items()}

fig = go.Figure()
for name, (bearings_deg, power_db) in beam_power_db.items():
    fig.add_scatter(x=bearings_deg, y=power_db, mode="lines", name=name)
for bearing in target_bearings_deg:
    fig.add_vline(x=bearing, line_dash="dot", annotation_text="Target")
fig.update_layout(
    template="plotly_white",
    autosize=True,
    width=800,
    height=400,
    title="Beam power with the same noise level at every sensor",
    xaxis_title="Bearing (degrees anticlockwise from +x)",
    yaxis_title="Mean beam power (dB)",
)
fig.show()

# %%
# Away from the targets:
#
# - **Independent** noise is equally strong on every beam.
# - **Isotropic** noise is stronger than independent noise on most beams, because sensors less than
#   half a wavelength apart share some of it.
# - **Directional** noise is weaker on beams clear of the lobe and much stronger inside it.
#
# The first target therefore stands out most in directional noise, while the second, just as loud,
# is masked by the lobe. Judged on independent noise alone, the two would look equally easy to
# detect.

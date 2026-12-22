"""Tests for ambient noise that is correlated between sensors."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import j0

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

FS = 2000.0
SOUND_SPEED = 1500.0
BAND_HZ = (100.0, 800.0)
PSD = 3.0
# Irregular in all three axes, with spacings from well below to above half a wavelength.
POSITIONS = np.array([[0.0, 0.0, 0.0], [0.6, 0.2, 0.1], [1.1, -0.7, 0.4], [-0.5, 1.6, -1.0]])


@pytest.fixture(scope="module")
def bp():
    """Import the real classes in isolation."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble import signal
    from bluepebble.signal import spatial

    yield SimpleNamespace(signal=signal, spatial=spatial)
    restore_real_bluepebble_imports(snapshot)


def _noise(bp, field=None, **overrides):
    """Return flat-spectrum noise, spherically isotropic unless given a field."""
    kwargs = dict(
        sampling_rate_hz=FS,
        duration_s=200.0,
        field=field or bp.signal.IsotropicNoiseField(),
        frequencies_hz=np.array(BAND_HZ),
        psd=np.full(2, PSD),
        sound_speed_mps=SOUND_SPEED,
        seed=11,
    )
    kwargs.update(overrides)
    return bp.signal.SpatialNoiseSignal(**kwargs)


def _cross_spectrum(x: np.ndarray, frequency_hz: float, width_hz: float = 10.0) -> np.ndarray:
    """Return the measured cross-spectral density ``(M, M)`` averaged over a narrow band."""
    spectrum = np.fft.fft(x, axis=1)
    near = np.abs(np.fft.fftfreq(x.shape[1], 1.0 / FS) - frequency_hz) <= width_hz / 2.0
    return spectrum[:, near] @ spectrum[:, near].conj().T / near.sum() / (x.shape[1] * FS)


def _rotated(positions: np.ndarray, angle_rad: float) -> np.ndarray:
    """Turn positions about the vertical."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return positions @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _sphere(count: int) -> np.ndarray:
    """Return evenly spread unit vectors, shape ``(3, count)``."""
    z = 1.0 - (2.0 * np.arange(count) + 1.0) / count
    azimuth = np.pi * (1.0 + np.sqrt(5.0)) * np.arange(count)
    horizontal = np.sqrt(1.0 - z**2)
    return np.stack([horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), z])


@pytest.mark.parametrize("geometry", ["spherical", "cylindrical"])
def test_coherence_is_the_integral_over_directions(bp, geometry) -> None:
    """The closed forms equal a sum of plane waves from evenly spread directions."""
    if geometry == "spherical":
        directions = _sphere(100_000)
    else:
        azimuth = 2.0 * np.pi * np.arange(1000) / 1000
        directions = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros(1000)])
    count = directions.shape[1]

    field = bp.signal.IsotropicNoiseField(geometry=geometry)
    frequencies = np.array([150.0, 750.0])
    coherence = field.coherence(frequencies, POSITIONS, SOUND_SPEED)
    for frequency, matrix in zip(frequencies, coherence, strict=True):
        waves = np.exp(2j * np.pi * frequency / SOUND_SPEED * POSITIONS @ directions)
        np.testing.assert_allclose(matrix, waves @ waves.conj().T / count, atol=1e-5)


def test_cylindrical_noise_ignores_vertical_separation(bp) -> None:
    """Horizontal waves reach a vertical line in phase."""
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [2.0, 0.0, 5.0]])
    field = bp.signal.IsotropicNoiseField(geometry="cylindrical")
    coherence = field.coherence(np.array([300.0]), positions, SOUND_SPEED)[0]
    assert coherence[0, 1] == pytest.approx(1.0)
    assert coherence[0, 2] == pytest.approx(j0(2.0 * np.pi * 300.0 * 2.0 / SOUND_SPEED))


@pytest.mark.parametrize("geometry", ["spherical", "cylindrical"])
def test_generated_noise_has_the_stated_density_and_coherence(bp, geometry) -> None:
    """The full density is at positive frequencies and the coherence is the field's."""
    field = bp.signal.IsotropicNoiseField(geometry=geometry)
    x = _noise(bp, field).generate_at(POSITIONS)
    assert x.shape == (4, 400_000)
    for frequency in (200.0, 700.0):
        expected = PSD * field.coherence(np.array([frequency]), POSITIONS, SOUND_SPEED)[0]
        # 2000 bins, so the standard error is about PSD / sqrt(2000).
        np.testing.assert_allclose(_cross_spectrum(x, frequency), expected, atol=0.1 * PSD)
    bandwidth = BAND_HZ[1] - BAND_HZ[0]
    np.testing.assert_allclose(np.mean(np.abs(x) ** 2, axis=1), PSD * bandwidth, rtol=0.02)


@pytest.mark.parametrize("num_samples", [2000, 2001])
def test_there_is_no_power_outside_the_spectrum(bp, num_samples) -> None:
    """Negative frequencies and those outside the PSD are empty."""
    x = _noise(bp).generate_at(POSITIONS, num_samples=num_samples)
    frequencies = np.fft.fftfreq(num_samples, 1.0 / FS)
    outside = (frequencies < BAND_HZ[0]) | (frequencies > BAND_HZ[1])
    power = np.abs(np.fft.fft(x, axis=1)) ** 2
    assert power[:, outside].max() < 1e-20 * power.max()


def test_psd_shape_and_amplitude_scale_the_noise(bp) -> None:
    """The PSD is interpolated between its entries and amplitude scales the output."""
    noise = _noise(bp, psd=np.array([1.0, 8.0]), amplitude_upa=2.0)
    x = noise.generate_at(POSITIONS)
    for frequency in (200.0, 700.0):
        expected = 4.0 * (1.0 + 7.0 * (frequency - 100.0) / 700.0)
        measured = np.diagonal(_cross_spectrum(x, frequency)).real
        np.testing.assert_allclose(measured, expected, rtol=0.1)


def test_baseband_noise_has_the_coherence_of_its_physical_frequency(bp) -> None:
    """A bin at f holds the noise at carrier + f, on both sides of the carrier."""
    carrier = 5000.0
    positions = 0.1 * POSITIONS
    noise = _noise(bp, frequencies_hz=np.array([4200.0, 5800.0]))
    x = noise.generate_at(positions, demodulation_frequency_hz=carrier)
    field = bp.signal.IsotropicNoiseField()
    for offset in (-600.0, 600.0):
        expected = PSD * field.coherence(np.array([carrier + offset]), positions, SOUND_SPEED)[0]
        np.testing.assert_allclose(_cross_spectrum(x, offset), expected, atol=0.1 * PSD)


def test_seed_makes_the_output_reproducible(bp) -> None:
    """The same seed repeats; successive calls and other seeds do not."""
    noise = _noise(bp)
    first = noise.generate_at(POSITIONS, num_samples=500)
    np.testing.assert_array_equal(first, _noise(bp).generate_at(POSITIONS, num_samples=500))
    assert not np.allclose(first, noise.generate_at(POSITIONS, num_samples=500))
    assert not np.allclose(first, _noise(bp, seed=12).generate_at(POSITIONS, num_samples=500))


def test_factors_are_reused_until_the_array_changes_shape(bp, monkeypatch) -> None:
    """Moving, turning or a new block length costs nothing; a new shape is factored again."""
    calls = []
    factor = bp.spatial._colouring_factors
    monkeypatch.setattr(
        bp.spatial, "_colouring_factors", lambda table: calls.append(1) or factor(table)
    )
    noise = _noise(bp)
    noise.generate_at(POSITIONS, num_samples=500)
    noise.generate_at(POSITIONS + [1e4, -2e4, 50.0], num_samples=501)
    noise.generate_at(_rotated(POSITIONS, 1.0), num_samples=500)
    assert len(calls) == 1
    noise.generate_at(1.1 * POSITIONS, num_samples=500)
    assert len(calls) == 2


def test_single_sensor_and_empty_block(bp) -> None:
    """One sensor needs no coherence, and an empty block is empty."""
    noise = _noise(bp)
    x = noise.generate_at(np.zeros((1, 3)))
    assert np.mean(np.abs(x) ** 2) == pytest.approx(PSD * 700.0, rel=0.02)
    assert noise.generate_at(POSITIONS, num_samples=0).shape == (4, 0)


def test_blocks_follow_the_geometry_at_steady_power(bp) -> None:
    """Each block has its own geometry's coherence, and joins do not change the level."""
    close = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    wide = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    x = _noise(bp).generate_blocks(np.stack([close, wide]), np.array([50.0, 150.0]))
    fifth = x.shape[1] // 5
    power = np.mean(np.abs(x.reshape(2, 5, fifth)) ** 2, axis=-1)
    np.testing.assert_allclose(power, PSD * 700.0, rtol=0.03)

    field = bp.signal.IsotropicNoiseField()
    for part, positions in ((x[:, :fifth], close), (x[:, -fifth:], wide)):
        expected = PSD * field.coherence(np.array([200.0]), positions, SOUND_SPEED)[0]
        np.testing.assert_allclose(
            _cross_spectrum(part, 200.0, width_hz=40.0), expected, atol=0.15 * PSD
        )


def test_blocks_with_one_shape_are_not_joined(bp) -> None:
    """Turning does not change isotropic noise, so it is rendered in one piece."""
    blocks = np.stack([POSITIONS, _rotated(POSITIONS, 0.5) + 10.0])
    np.testing.assert_array_equal(
        _noise(bp).generate_blocks(blocks, np.array([0.5, 1.5]), num_samples=4000),
        _noise(bp).generate_at(POSITIONS, num_samples=4000),
    )


@pytest.mark.parametrize(
    ("width_deg", "azimuth_deg", "elevation_deg"),
    [(10.0, 40.0, 0.0), (60.0, -120.0, 35.0), (360.0, 170.0, -80.0)],
)
def test_lobe_coherence_is_the_integral_over_directions(
    bp, width_deg, azimuth_deg, elevation_deg
) -> None:
    """The closed form equals a weighted sum of plane waves, with the steering sign."""
    lobe = bp.signal.NoiseLobe(
        azimuth_rad=np.deg2rad(azimuth_deg),
        elevation_rad=np.deg2rad(elevation_deg),
        half_power_width_rad=np.deg2rad(width_deg),
    )
    directions = _sphere(200_000)
    density = np.exp(lobe.concentration * (lobe.direction @ directions - 1.0))
    field = bp.signal.DirectionalNoiseField(lobes=[lobe])
    frequencies = np.array([150.0, 750.0])
    coherence = field.coherence(frequencies, POSITIONS, SOUND_SPEED)
    for frequency, matrix in zip(frequencies, coherence, strict=True):
        waves = np.exp(2j * np.pi * frequency / SOUND_SPEED * POSITIONS @ directions)
        expected = (waves * density) @ waves.conj().T / density.sum()
        np.testing.assert_allclose(matrix, expected, atol=1e-5)


def test_lobe_has_half_its_peak_density_at_its_half_power_width(bp) -> None:
    """The stated width is the full angle between half-density directions."""
    width = np.deg2rad(30.0)
    lobe = bp.signal.NoiseLobe(azimuth_rad=0.0, half_power_width_rad=width)
    density = np.exp(lobe.concentration * (np.cos(width / 2.0) - 1.0))
    assert density == pytest.approx(0.5)


def test_very_narrow_lobe_is_a_plane_wave(bp) -> None:
    """A tiny width neither overflows nor loses precision."""
    lobe = bp.signal.NoiseLobe(
        azimuth_rad=0.7, elevation_rad=0.2, half_power_width_rad=np.deg2rad(1e-3)
    )
    coherence = lobe.coherence(np.array([700.0]), POSITIONS, SOUND_SPEED)[0]
    wave = np.exp(2j * np.pi * 700.0 / SOUND_SPEED * POSITIONS @ lobe.direction)
    np.testing.assert_allclose(coherence, np.outer(wave, wave.conj()), atol=1e-6)


def _two_lobes(bp, **overrides):
    """Return a narrow and a broad lobe over an isotropic background."""
    kwargs = dict(
        lobes=[
            bp.signal.NoiseLobe(azimuth_rad=0.5, half_power_width_rad=0.2, weight=3.0),
            bp.signal.NoiseLobe(
                azimuth_rad=-2.0, elevation_rad=0.6, half_power_width_rad=1.0, weight=1.0
            ),
        ],
        isotropic_fraction=0.2,
    )
    kwargs.update(overrides)
    return bp.signal.DirectionalNoiseField(**kwargs)


def test_field_is_its_parts_weighted_by_their_power(bp) -> None:
    """Lobes share what the background leaves, so the diagonal stays one."""
    field = _two_lobes(bp)
    args = (np.array([300.0]), POSITIONS, SOUND_SPEED)
    expected = (
        0.2 * bp.signal.isotropic_coherence(*args)
        + 0.6 * field.lobes[0].coherence(*args)
        + 0.2 * field.lobes[1].coherence(*args)
    )
    coherence = field.coherence(*args)
    np.testing.assert_allclose(coherence, expected)
    np.testing.assert_allclose(np.diagonal(coherence, axis1=1, axis2=2), 1.0)


def test_fully_isotropic_directional_field_is_the_isotropic_field(bp) -> None:
    """With no power in the lobes the noise is the isotropic model's, sample for sample."""
    field = _two_lobes(bp, isotropic_fraction=1.0)
    np.testing.assert_array_equal(
        _noise(bp, field).generate_at(POSITIONS, num_samples=1000),
        _noise(bp).generate_at(POSITIONS, num_samples=1000),
    )


def test_directional_noise_has_the_stated_density_and_coherence(bp) -> None:
    """Generated noise has the field's complex coherence and the same level at every sensor."""
    field = _two_lobes(bp)
    x = _noise(bp, field).generate_at(POSITIONS + [5e3, -2e4, -100.0])
    for frequency in (200.0, 700.0):
        expected = PSD * field.coherence(np.array([frequency]), POSITIONS, SOUND_SPEED)[0]
        np.testing.assert_allclose(_cross_spectrum(x, frequency), expected, atol=0.1 * PSD)
    np.testing.assert_allclose(np.mean(np.abs(x) ** 2, axis=1), PSD * 700.0, rtol=0.02)


@pytest.mark.parametrize("width_deg", [1.0, 15.0, 90.0, 360.0])
@pytest.mark.parametrize("azimuth_deg", [0.0, 70.0])
def test_frequency_table_is_fine_enough_for_a_long_array(bp, width_deg, azimuth_deg) -> None:
    """Between table entries a lobe's coherence is right to 0.02, even at endfire."""
    positions = np.zeros((40, 3))
    positions[:, 0] = 1.5 * np.arange(40)
    lobe = bp.signal.NoiseLobe(
        azimuth_rad=np.deg2rad(azimuth_deg), half_power_width_rad=np.deg2rad(width_deg)
    )
    noise = _noise(bp, bp.signal.DirectionalNoiseField(lobes=[lobe]))
    (component,) = noise.field._components()
    grid_hz, (factors,) = noise._factors([component], positions, BAND_HZ)
    # The bins furthest from an entry are half way between two.
    entries = np.arange(0, grid_hz.size - 1, 37)
    frequencies = 0.5 * (grid_hz[entries] + grid_hz[entries + 1])
    delays_s = positions @ component.phase_direction / SOUND_SPEED
    phase = np.exp(2j * np.pi * frequencies[:, None] * delays_s)
    coloured = phase[:, :, None] * factors[entries]
    rendered = coloured @ coloured.conj().swapaxes(1, 2)
    exact = lobe.coherence(frequencies, positions, SOUND_SPEED)
    assert np.abs(rendered - exact).max() < 0.02


def test_turning_the_array_refactors_directional_noise(bp, monkeypatch) -> None:
    """Unlike isotropic noise, a lobe looks different to an array that has turned."""
    calls = []
    factor = bp.spatial._colouring_factors
    monkeypatch.setattr(
        bp.spatial, "_colouring_factors", lambda table: calls.append(1) or factor(table)
    )
    noise = _noise(bp, _two_lobes(bp))
    noise.generate_at(POSITIONS, num_samples=500)
    noise.generate_at(POSITIONS + 100.0, num_samples=500)
    assert len(calls) == 3
    noise.generate_at(_rotated(POSITIONS, 1.0), num_samples=500)
    assert len(calls) == 6


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"half_power_width_rad": 0.0}, "half_power_width_rad"),
        ({"half_power_width_rad": 7.0}, "half_power_width_rad"),
        ({"elevation_rad": 2.0}, "elevation_rad"),
        ({"azimuth_rad": np.nan}, "azimuth_rad"),
        ({"weight": 0.0}, "weight"),
    ],
)
def test_invalid_lobes_are_rejected(bp, overrides, message) -> None:
    """Out-of-range lobe settings are rejected."""
    with pytest.raises(ValueError, match=message):
        bp.signal.NoiseLobe(**{"azimuth_rad": 0.0, "half_power_width_rad": 0.5, **overrides})


def test_invalid_directional_fields_are_rejected(bp) -> None:
    """A field needs a lobe and a fraction between zero and one."""
    with pytest.raises(ValueError, match="at least one"):
        bp.signal.DirectionalNoiseField(lobes=[])
    with pytest.raises(ValueError, match="isotropic_fraction"):
        _two_lobes(bp, isotropic_fraction=1.5)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"frequencies_hz": np.array([100.0])}, "at least two"),
        ({"frequencies_hz": np.array([800.0, 100.0])}, "ascending"),
        ({"frequencies_hz": np.array([-1.0, 100.0])}, "non-negative"),
        ({"psd": np.ones(3)}, "does not match"),
        ({"psd": np.array([1.0, -1.0])}, "psd must be"),
        ({"psd": np.array([np.inf, 1.0])}, "psd must be"),
        ({"sound_speed_mps": 0.0}, "must be positive"),
    ],
)
def test_invalid_settings_are_rejected(bp, overrides, message) -> None:
    """Malformed spectra and sound speeds are rejected."""
    with pytest.raises(ValueError, match=message):
        _noise(bp, **overrides)


def test_invalid_geometry_is_rejected(bp) -> None:
    """Unknown fields, malformed positions and unordered blocks are rejected."""
    with pytest.raises(ValueError, match="spherical"):
        bp.signal.IsotropicNoiseField(geometry="square")
    with pytest.raises(ValueError, match="must have shape"):
        _noise(bp).generate_at(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="finite"):
        _noise(bp).generate_at(np.full((2, 3), np.nan))
    with pytest.raises(ValueError, match="ascending"):
        _noise(bp).generate_blocks(np.stack([POSITIONS, POSITIONS]), np.array([1.0, 1.0]))

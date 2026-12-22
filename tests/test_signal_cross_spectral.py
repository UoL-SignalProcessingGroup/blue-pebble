"""Tests for CrossSpectralNoiseSignal and its helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import csd, welch

from .support import isolate_real_bluepebble_imports, restore_real_bluepebble_imports

FS = 1000.0
DURATION_S = 200.0
BAND_HZ = (100.0, 300.0)
NPERSEG = 1024


@pytest.fixture(scope="module")
def bp():
    """Import the real classes in isolation."""
    snapshot = isolate_real_bluepebble_imports()
    from bluepebble.signal import CrossSpectralNoiseSignal, isotropic_coherence, power_law_psd

    yield SimpleNamespace(
        CrossSpectralNoiseSignal=CrossSpectralNoiseSignal,
        isotropic_coherence=isotropic_coherence,
        power_law_psd=power_law_psd,
    )
    restore_real_bluepebble_imports(snapshot)


def _table(psd: float = 2.0, coherence: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Return a flat two-sensor cross-spectrum on a 1 Hz grid."""
    frequencies = np.arange(BAND_HZ[0], BAND_HZ[1] + 0.5, 1.0)
    matrix = psd * np.array([[1.0, coherence], [coherence, 1.0]], dtype=np.complex128)
    return frequencies, np.broadcast_to(matrix, (frequencies.size, 2, 2)).copy()


def _noise(bp, **overrides):
    """Return a noise model over the default table."""
    frequencies, table = _table()
    kwargs = dict(
        sampling_rate_hz=FS,
        duration_s=DURATION_S,
        frequencies_hz=frequencies,
        csd=table,
        seed=7,
    )
    kwargs.update(overrides)
    return bp.CrossSpectralNoiseSignal(**kwargs)


def test_output_has_the_prescribed_cross_spectrum(bp) -> None:
    """Measured PSD and cross-spectrum match the table."""
    x = _noise(bp).generate(num_sensors=2)
    assert x.shape == (2, int(FS * DURATION_S))
    assert np.isrealobj(x)

    f, s11 = welch(x[0], fs=FS, nperseg=NPERSEG)
    _, s12 = csd(x[0], x[1], fs=FS, nperseg=NPERSEG)
    inside = (f > BAND_HZ[0] + 5.0) & (f < BAND_HZ[1] - 5.0)
    np.testing.assert_allclose(np.median(s11[inside]), 2.0, rtol=0.05)
    np.testing.assert_allclose(np.median(s12[inside].real / s11[inside]), 0.6, atol=0.03)


def test_output_has_no_power_outside_the_table(bp) -> None:
    """No power outside the table."""
    x = _noise(bp).generate(num_sensors=2)
    f, s11 = welch(x[0], fs=FS, nperseg=NPERSEG)
    outside = (f < BAND_HZ[0] - 10.0) | (f > BAND_HZ[1] + 10.0)
    assert np.max(s11[outside]) < 1e-3 * 2.0


def test_seed_makes_the_output_reproducible(bp) -> None:
    """Seeds are reproducible."""
    np.testing.assert_array_equal(
        _noise(bp).generate(num_sensors=2), _noise(bp).generate(num_sensors=2)
    )
    assert not np.array_equal(
        _noise(bp).generate(num_sensors=2), _noise(bp, seed=8).generate(num_sensors=2)
    )


def test_blocks_follow_their_own_level(bp) -> None:
    """Each block sets the level around its centre."""
    _, quiet = _table(psd=1.0)
    _, loud = _table(psd=4.0)
    noise = _noise(
        bp,
        csd=np.stack([quiet, loud]),
        block_times_s=np.array([0.25, 0.75]) * DURATION_S,
    )
    x = noise.generate(num_sensors=2)
    quarter = x.shape[1] // 4
    ratio = np.mean(x[:, -quarter:] ** 2) / np.mean(x[:, :quarter] ** 2)
    assert ratio == pytest.approx(4.0, rel=0.05)


def test_gain_history_scales_the_output(bp) -> None:
    """A constant gain scales the output."""
    flat = _noise(bp).generate(num_sensors=2)
    gained = _noise(bp, gain_times_s=np.array([0.0, DURATION_S]), gain_db=np.array([6.0, 6.0]))
    np.testing.assert_allclose(gained.generate(num_sensors=2), flat * 10 ** (6.0 / 20.0))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"csd": None}, "needs both"),
        ({"csd": np.zeros((3, 2, 2))}, "does not match 201 frequencies"),
        ({"csd": np.zeros((2, 201, 2, 2))}, "block_times_s"),
        ({"csd": np.zeros((201, 2))}, "must have shape"),
    ],
)
def test_invalid_tables_are_rejected(bp, overrides, message) -> None:
    """Malformed tables are rejected."""
    with pytest.raises(ValueError, match=message):
        _noise(bp, **overrides)


def test_sensor_count_must_match_the_table(bp) -> None:
    """The sensor count must match the table."""
    with pytest.raises(ValueError, match="describes 2 sensors"):
        _noise(bp).generate(num_sensors=3)


def test_isotropic_coherence_is_a_sinc_of_separation(bp) -> None:
    """Coherence is sinc(2 f d / c)."""
    positions = np.array([0.0, 0.75, 1.5])
    coherence = bp.isotropic_coherence(np.array([500.0, 1000.0]), positions, 1500.0)
    np.testing.assert_allclose(np.diagonal(coherence, axis1=1, axis2=2), 1.0)
    assert coherence[1, 0, 1] == pytest.approx(0.0, abs=1e-12)
    assert coherence[0, 0, 1] == pytest.approx(np.sinc(0.5))


def test_isotropic_coherence_takes_3d_positions(bp) -> None:
    """A line array in 3-D gives the 1-D answer, and distance counts every axis."""
    frequencies = np.array([200.0, 700.0])
    along = np.array([0.0, 0.75, 2.0])
    direction = np.array([2.0, -1.0, 2.0]) / 3.0
    np.testing.assert_allclose(
        bp.isotropic_coherence(frequencies, along[:, None] * direction, 1500.0),
        bp.isotropic_coherence(frequencies, along, 1500.0),
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="must have shape"):
        bp.isotropic_coherence(frequencies, np.zeros((3, 2)), 1500.0)


def test_power_law_psd_is_anchored_at_the_reference(bp) -> None:
    """The level is anchored at the reference frequency."""
    psd = bp.power_law_psd(np.array([500.0, 1000.0, 2000.0]), 3.0, -2.0)
    np.testing.assert_allclose(psd, [12.0, 3.0, 0.75])

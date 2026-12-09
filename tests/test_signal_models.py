"""Coverage-oriented tests for signal models."""

from __future__ import annotations

import numpy as np

from .support import (
    install_fake_stonesoup,
    install_repo_package,
    load_module_from_repo,
    load_package_module_from_repo,
)


def test_white_and_coloured_noise_generate_expected_shapes(monkeypatch) -> None:
    """Ambient noise generators should return correctly shaped complex arrays."""
    install_fake_stonesoup(monkeypatch)
    ambient = load_module_from_repo("bluepebble/signal/random.py", "bluepebble.signal.random")

    white = ambient.WhiteNoiseSignal(amplitude_upa=2.0, duration_s=0.25, sampling_rate_hz=16)
    white_out = white.generate(num_sensors=3)
    assert white_out.shape == (3, 4)
    assert np.iscomplexobj(white_out)

    coloured = ambient.ColouredNoiseSignal(
        spectral_exponent=-1.0,
        amplitude_upa=1.5,
        duration_s=0.25,
        sampling_rate_hz=16,
    )
    coloured_out = coloured.generate(num_sensors=2)
    assert coloured_out.shape == (2, 4)
    assert np.iscomplexobj(coloured_out)
    assert np.isfinite(coloured_out).all()


def test_synthetic_signal_seed_gives_reproducible_output(monkeypatch) -> None:
    """Same seed should produce same SyntheticAnthropogenicSignal waveforms across instances."""
    install_fake_stonesoup(monkeypatch)

    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.signal", "bluepebble/signal")
    load_package_module_from_repo("bluepebble/signal/base.py", "bluepebble.signal.base")
    load_package_module_from_repo("bluepebble/signal/utils.py", "bluepebble.signal.utils")
    anthropogenic = load_package_module_from_repo(
        "bluepebble/signal/anthropogenic.py", "bluepebble.signal.anthropogenic"
    )

    from types import SimpleNamespace

    source = SimpleNamespace(
        metadata={
            "amplitudes_upa": np.array([1.0]),
            "frequencies_hz": np.array([4.0]),
            "phases_rad": np.array([0.0]),
            "tonal_bandwidth_hz": 2.0,
            "noise_amplitude_upa": 1.0,
            "noise_spectral_exponent": -1.0,
        }
    )

    def _make(seed):
        return anthropogenic.SyntheticAnthropogenicSignal(
            duration_s=0.5,
            sampling_rate_hz=32,
            frame_len=16,
            hop_factor=4,
            # Inside this rate's 16 Hz Nyquist; the default band lies wholly above it.
            noise_freq_range_hz=(2.0, 16.0),
            seed=seed,
        )

    a = _make(42)
    b = _make(42)
    c = _make(99)

    a.compute_stft(source)
    b.compute_stft(source)
    c.compute_stft(source)

    np.testing.assert_array_equal(a.get_source_signal(), b.get_source_signal())
    assert not np.allclose(a.get_source_signal(), c.get_source_signal())


def test_ambient_noise_seed_gives_reproducible_output(monkeypatch) -> None:
    """Same seed should produce identical noise realisations; different seeds should not."""
    install_fake_stonesoup(monkeypatch)
    ambient = load_module_from_repo("bluepebble/signal/random.py", "bluepebble.signal.random")

    a = ambient.WhiteNoiseSignal(amplitude_upa=1.0, duration_s=0.5, sampling_rate_hz=16, seed=42)
    b = ambient.WhiteNoiseSignal(amplitude_upa=1.0, duration_s=0.5, sampling_rate_hz=16, seed=42)
    c = ambient.WhiteNoiseSignal(amplitude_upa=1.0, duration_s=0.5, sampling_rate_hz=16, seed=99)

    np.testing.assert_array_equal(a.generate(num_sensors=2), b.generate(num_sensors=2))
    assert not np.array_equal(a.generate(num_sensors=2), c.generate(num_sensors=2))

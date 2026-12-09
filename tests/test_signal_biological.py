"""Tests for biological acoustic signal models."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from .support import (
    install_fake_stonesoup,
    install_repo_package,
    load_package_module_from_repo,
)

# Sampling rates that satisfy each model's bandpass filter requirements.
FS_SHRIMP = 48_000  # needs > 30 kHz for 2–15 kHz bandpass
FS_WHALE = 8_000  # sufficient for 50–1500 Hz bandpass


def _load_biological(monkeypatch):
    """Load the biological module with lightweight stubs."""
    install_fake_stonesoup(monkeypatch)
    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.signal", "bluepebble/signal")
    load_package_module_from_repo("bluepebble/signal/utils.py", "bluepebble.signal.utils")
    load_package_module_from_repo("bluepebble/signal/base.py", "bluepebble.signal.base")
    return load_package_module_from_repo(
        "bluepebble/signal/biological.py", "bluepebble.signal.biological"
    )


def _source(amplitude_upa: float = 1.0, position: list | None = None) -> SimpleNamespace:
    """Build a minimal source state for biological signal tests."""
    pos = position if position is not None else [0.0, 0.0, 10.0]
    return SimpleNamespace(
        metadata={"amplitude_upa": amplitude_upa, "position_mapping": list(range(len(pos)))},
        state_vector=np.array([[p] for p in pos]),
    )


def _whale(bio, duration_s=10.0, **kw):
    defaults = dict(
        duration_s=duration_s,
        sampling_rate_hz=FS_WHALE,
        start_freq_hz=200.0,
        end_freq_hz=800.0,
        call_duration_s=1.0,
        min_harmonics=1,
        max_harmonics=2,
        low_cutoff_hz=50.0,
        high_cutoff_hz=1500.0,
    )
    defaults.update(kw)
    return bio.WhaleCallSignal(**defaults)


def _rms(x: np.ndarray) -> float:
    """Return root-mean-square amplitude of array x."""
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


# ── Module-level helpers ──────────────────────────────────────────────────────


def test_get_source_amplitude_reads_metadata(monkeypatch) -> None:
    """_get_source_amplitude_upa should return the amplitude from source metadata."""
    bio = _load_biological(monkeypatch)
    assert bio._get_source_amplitude_upa(_source(amplitude_upa=7.5)) == pytest.approx(7.5)


def test_get_source_amplitude_missing_key_raises(monkeypatch) -> None:
    """Missing amplitude_upa metadata key should raise ValueError."""
    bio = _load_biological(monkeypatch)
    with pytest.raises(ValueError, match="amplitude_upa"):
        bio._get_source_amplitude_upa(SimpleNamespace(metadata={}))


# ── WhaleCallSignal._create_call_template ─────────────────────────────────────


def test_create_call_template_length(monkeypatch) -> None:
    """Template length must equal duration × sampling_rate."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio)
    duration = 0.5
    assert len(m._create_call_template(duration, [200.0, 800.0])) == int(duration * FS_WHALE)


def test_create_call_template_empty_for_zero_duration(monkeypatch) -> None:
    """A zero-duration call should yield an empty template."""
    bio = _load_biological(monkeypatch)
    assert len(_whale(bio)._create_call_template(0.0, [200.0, 800.0])) == 0


def test_create_call_template_finite_values(monkeypatch) -> None:
    """All template samples must be finite (no NaN/Inf)."""
    bio = _load_biological(monkeypatch)
    template = _whale(bio)._create_call_template(0.5, [200.0, 800.0])
    assert np.all(np.isfinite(template))


def test_create_call_template_four_point_contour_uses_cubic(monkeypatch) -> None:
    """Four contour points trigger cubic interpolation; output must still be finite."""
    bio = _load_biological(monkeypatch)
    contour = [200.0, 400.0, 600.0, 800.0]
    template = _whale(bio)._create_call_template(0.5, contour)
    assert len(template) == int(0.5 * FS_WHALE)
    assert np.all(np.isfinite(template))


def test_create_call_template_vibrato_changes_output(monkeypatch) -> None:
    """Enabling vibrato modifies the output relative to no vibrato."""
    bio = _load_biological(monkeypatch)
    m_plain = _whale(bio, vibrato_rate_hz=0.0, vibrato_depth_hz=0.0, seed=0)
    m_vib = _whale(bio, vibrato_rate_hz=3.0, vibrato_depth_hz=20.0, seed=0)
    t1 = m_plain._create_call_template(0.5, [200.0, 500.0])
    t2 = m_vib._create_call_template(0.5, [200.0, 500.0])
    assert not np.allclose(t1, t2)


def test_create_call_template_biphonation_changes_output(monkeypatch) -> None:
    """Biphonation adds a second voice; output must differ from the pure tonal."""
    bio = _load_biological(monkeypatch)
    m_plain = _whale(bio, add_biphonation=False, seed=42)
    m_bi = _whale(bio, add_biphonation=True, biphonic_amplitude_ratio=0.5, seed=42)
    t1 = m_plain._create_call_template(0.5, [200.0, 500.0])
    t2 = m_bi._create_call_template(0.5, [200.0, 500.0])
    assert not np.allclose(t1, t2)


def test_create_call_template_breathy_noise_changes_output(monkeypatch) -> None:
    """Adding breathy noise must change the template relative to the clean tonal."""
    bio = _load_biological(monkeypatch)
    m_plain = _whale(bio, add_breathy_noise=False, seed=7)
    m_breathy = _whale(bio, add_breathy_noise=True, breathy_noise_amount=0.3, seed=7)
    t1 = m_plain._create_call_template(0.5, [200.0, 500.0])
    t2 = m_breathy._create_call_template(0.5, [200.0, 500.0])
    assert not np.allclose(t1, t2)


def test_create_call_template_energy_within_bandpass(monkeypatch) -> None:
    """≥ 80 % of signal energy should lie within the configured bandpass band."""
    bio = _load_biological(monkeypatch)
    low, high = 200.0, 800.0
    m = _whale(bio, low_cutoff_hz=low, high_cutoff_hz=high)
    template = m._create_call_template(1.0, [300.0, 600.0])
    freqs = np.fft.rfftfreq(len(template), d=1.0 / FS_WHALE)
    power = np.abs(np.fft.rfft(template)) ** 2
    in_band = np.sum(power[(freqs >= low) & (freqs <= high)])
    assert in_band / np.sum(power) > 0.80


def test_create_call_template_sub_harmonics_change_output(monkeypatch) -> None:
    """Sub-harmonics add extra energy and should alter the waveform."""
    bio = _load_biological(monkeypatch)
    m_plain = _whale(bio, sub_harmonic_ratios=None, seed=1)
    m_sub = _whale(bio, sub_harmonic_ratios=[0.5], sub_harmonic_amplitude_ratio=0.5, seed=1)
    t1 = m_plain._create_call_template(0.5, [400.0, 600.0])
    t2 = m_sub._create_call_template(0.5, [400.0, 600.0])
    assert not np.allclose(t1, t2)


def test_create_call_template_envelope_taper_reduces_edges(monkeypatch) -> None:
    """Tukey window taper must reduce RMS amplitude at the signal edges."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, envelope_taper_ratio=0.25)
    template = m._create_call_template(0.5, [200.0, 500.0])
    n = len(template)
    edge_rms = np.sqrt(np.mean(template[: n // 8] ** 2))
    mid_rms = np.sqrt(np.mean(template[n // 4 : 3 * n // 4] ** 2))
    assert edge_rms < mid_rms


# ── WhaleCallSignal call-sequence helpers ─────────────────────────────────────


def test_random_call_sequence_events_have_required_keys(monkeypatch) -> None:
    """Each event dict from _generate_random_call_sequence must have the required keys."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, duration_s=30.0, mean_call_interval_s=5.0, interval_jitter_s=1.0)
    events = m._generate_random_call_sequence(_source())
    assert len(events) > 0
    for ev in events:
        assert {"start_time", "duration", "contour_freqs", "amplitude"} <= ev.keys()


def test_random_call_sequence_positive_durations(monkeypatch) -> None:
    """All events in a random call sequence must have positive duration."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, duration_s=30.0, mean_call_interval_s=5.0)
    for ev in m._generate_random_call_sequence(_source()):
        assert ev["duration"] > 0.0


def test_call_sequence_no_overlaps(monkeypatch) -> None:
    """_generate_call_sequence must guarantee non-overlapping events."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, duration_s=60.0, mean_call_interval_s=3.0, interval_jitter_s=2.0)
    events = m._generate_call_sequence(_source())
    for i in range(1, len(events)):
        prev_end = events[i - 1]["start_time"] + events[i - 1]["duration"]
        assert events[i]["start_time"] >= prev_end - 1e-9


def test_call_sequence_events_within_duration(monkeypatch) -> None:
    """All call events must have start times within the signal duration."""
    bio = _load_biological(monkeypatch)
    duration = 30.0
    m = _whale(bio, duration_s=duration, mean_call_interval_s=5.0)
    for ev in m._generate_call_sequence(_source()):
        assert 0.0 <= ev["start_time"] < duration


def test_structured_song_empty_without_themes(monkeypatch) -> None:
    """Structured song with no themes or phrases should return an empty sequence."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, song_structure_enabled=True, song_themes=None, song_phrases=None)
    assert m._generate_structured_song_sequence(_source()) == []


def test_structured_song_generates_events(monkeypatch) -> None:
    """A valid structured song configuration should produce at least one event."""
    bio = _load_biological(monkeypatch)
    m = _whale(
        bio,
        duration_s=60.0,
        song_structure_enabled=True,
        song_themes=[[50.0, 100.0], [-50.0, -100.0]],
        song_phrases=[[0, 1, 0]],
        theme_base_freq_hz=200.0,
        theme_duration_s=1.0,
        mean_call_interval_s=2.0,
    )
    events = m._generate_structured_song_sequence(_source())
    assert len(events) > 0


def test_structured_song_invalid_theme_index_skipped(monkeypatch) -> None:
    """Out-of-range theme indices in a phrase should be silently skipped."""
    bio = _load_biological(monkeypatch)
    m = _whale(
        bio,
        duration_s=60.0,
        song_structure_enabled=True,
        song_themes=[[50.0]],
        song_phrases=[[0, 99]],  # 99 is out of range
        theme_base_freq_hz=200.0,
        theme_duration_s=1.0,
        mean_call_interval_s=2.0,
    )
    # Should not raise; invalid index is silently skipped
    events = m._generate_structured_song_sequence(_source())
    assert isinstance(events, list)


# ── WhaleCallSignal end-to-end ────────────────────────────────────────────────


def test_whale_generate_base_signal_length(monkeypatch) -> None:
    """_generate_base_signal must return exactly num_samples samples."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, duration_s=5.0, mean_call_interval_s=2.0)
    assert len(m._generate_base_signal(_source())) == m.num_samples


def test_whale_generate_nonzero(monkeypatch) -> None:
    """30 s window with 5 s mean interval should produce at least one call."""
    bio = _load_biological(monkeypatch)
    m = _whale(bio, duration_s=30.0, mean_call_interval_s=5.0, interval_jitter_s=1.0)
    assert np.any(m._generate_base_signal(_source(amplitude_upa=1.0)) != 0.0)


def test_base_signal_is_one_sided_with_the_rms_of_the_real_pressure(monkeypatch) -> None:
    """The whale's base signal has no negative-frequency power and the real waveform's RMS.

    The source states no RMS level (``amplitude_upa`` scales a template), so the level
    convention is checked against the real pressure. The one-sided form drops what the
    pressure holds at fs/2 and half of what it holds at 0 Hz; for the whale both differences
    were below 1e-11 of the RMS.
    """
    bio = _load_biological(monkeypatch)
    real = _whale(bio, duration_s=20.0, seed=5)._real_waveform(_source())
    one_sided = _whale(bio, duration_s=20.0, seed=5)._generate_base_signal(_source())
    rms = _rms(real)
    assert rms > 0.0

    spectrum_power = np.abs(np.fft.fft(one_sided)) ** 2
    negative = spectrum_power[np.fft.fftfreq(len(one_sided)) < 0].sum()
    assert negative < 1e-12 * spectrum_power.sum()
    assert _rms(one_sided) == pytest.approx(rms, rel=1e-5)
    np.testing.assert_allclose(one_sided.real, real / np.sqrt(2.0), atol=1e-4 * rms)

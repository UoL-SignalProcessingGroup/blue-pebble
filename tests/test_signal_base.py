"""Tests for Signal root properties and Biological base generation helpers."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from .support import (
    install_fake_stonesoup,
    install_repo_package,
    load_package_module_from_repo,
)

# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _load_signal_base(monkeypatch):
    """Load ``bluepebble.signal.base`` with lightweight Stone Soup stubs."""
    install_fake_stonesoup(monkeypatch)
    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.signal", "bluepebble/signal")
    load_package_module_from_repo("bluepebble/signal/utils.py", "bluepebble.signal.utils")
    return load_package_module_from_repo("bluepebble/signal/base.py", "bluepebble.signal.base")


def _load_biological(monkeypatch):
    """Load ``bluepebble.signal.biological`` with lightweight stubs."""
    install_fake_stonesoup(monkeypatch)
    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.signal", "bluepebble/signal")
    load_package_module_from_repo("bluepebble/signal/utils.py", "bluepebble.signal.utils")
    load_package_module_from_repo("bluepebble/signal/base.py", "bluepebble.signal.base")
    return load_package_module_from_repo(
        "bluepebble/signal/biological.py", "bluepebble.signal.biological"
    )


# ---------------------------------------------------------------------------
# Signal root class tests
# ---------------------------------------------------------------------------


def test_signal_num_samples(monkeypatch) -> None:
    """``num_samples`` should equal ``int(duration_s * sampling_rate_hz)``."""
    signal_base = _load_signal_base(monkeypatch)
    model = signal_base.Signal(duration_s=0.5, sampling_rate_hz=8)
    assert model.num_samples == 4


# ---------------------------------------------------------------------------
# Biological base-class interface tests
# ---------------------------------------------------------------------------


def test_source_waveform_rejects_non_1d_base_signal(monkeypatch) -> None:
    """Generated base signals must be one-dimensional arrays."""
    bio = _load_biological(monkeypatch)

    class MatrixSignal(bio.BiologicalSignal):
        def _generate_base_signal(self, source):
            return np.ones((2, 2), dtype=np.complex128)

    model = MatrixSignal(duration_s=1.0, sampling_rate_hz=8)

    with pytest.raises(ValueError, match="must return a one-dimensional array"):
        model.get_source_waveform(source=None)


def test_source_waveform_pads_short_base_signal(monkeypatch) -> None:
    """Short base signals should be zero-padded to ``num_samples``."""
    bio = _load_biological(monkeypatch)

    class ShortSignal(bio.BiologicalSignal):
        def _generate_base_signal(self, source):
            return np.array([1.0 + 1.0j, 2.0 + 2.0j], dtype=np.complex128)

    model = ShortSignal(duration_s=0.5, sampling_rate_hz=8, frame_len=4)

    with pytest.warns(UserWarning, match="zero-padding"):
        output = model.get_source_waveform(source=None)

    assert output.shape == (4,)
    np.testing.assert_allclose(
        output,
        np.array([1.0 + 1.0j, 2.0 + 2.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128),
        rtol=1e-12,
        atol=1e-12,
    )


def test_source_waveform_truncates_long_base_signal(monkeypatch) -> None:
    """Long base signals should be truncated to ``num_samples``."""
    bio = _load_biological(monkeypatch)

    class LongSignal(bio.BiologicalSignal):
        def _generate_base_signal(self, source):
            return np.array(
                [1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j, 4.0 + 0.0j, 5.0 + 0.0j],
                dtype=np.complex128,
            )

    model = LongSignal(duration_s=0.5, sampling_rate_hz=8, frame_len=4)

    with pytest.warns(UserWarning, match="truncating"):
        output = model.get_source_waveform(source=None)

    assert output.shape == (4,)
    np.testing.assert_allclose(
        output,
        np.array([1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j, 4.0 + 0.0j], dtype=np.complex128),
        rtol=1e-12,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Hierarchy verification tests
# ---------------------------------------------------------------------------


def test_hierarchy_biological_is_a_source_signal(monkeypatch) -> None:
    """``BiologicalSignal`` shares the source lifecycle, and so the ``Signal`` root."""
    bio = _load_biological(monkeypatch)
    signal_base = sys.modules["bluepebble.signal.base"]
    assert issubclass(bio.BiologicalSignal, signal_base.SourceSignal)
    assert issubclass(signal_base.SourceSignal, signal_base.Signal)


def test_hierarchy_signal_root_has_no_generate(monkeypatch) -> None:
    """``Signal`` is the unified root — it does not expose a ``generate()`` method."""
    signal_base = _load_signal_base(monkeypatch)
    assert not hasattr(signal_base.Signal, "generate")


def test_hierarchy_biological_has_no_generate(monkeypatch) -> None:
    """The simulators propagate a biological source, so it has no ``generate()`` of its own."""
    bio = _load_biological(monkeypatch)
    assert not hasattr(bio.BiologicalSignal, "generate")

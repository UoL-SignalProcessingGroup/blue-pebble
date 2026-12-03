"""Tests for plotting helpers and figure construction."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from .support import (
    install_fake_stonesoup,
    install_fake_stonesoup_plotter_modules,
    install_repo_package,
    load_package_module_from_repo,
)


def _load_plotter(monkeypatch):
    """Load ``plotter.py`` with minimal package scaffolding."""
    install_fake_stonesoup(monkeypatch)
    install_fake_stonesoup_plotter_modules(monkeypatch)
    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.detector", "bluepebble/detector")
    load_package_module_from_repo(
        "bluepebble/detector/metrics.py",
        "bluepebble.detector.metrics",
    )
    return load_package_module_from_repo("bluepebble/plotter.py", "bluepebble.plotter")


def test_distance_axis_scale_switches_to_kilometres(monkeypatch) -> None:
    """Large coordinate magnitudes should be displayed in kilometres."""
    plotter = _load_plotter(monkeypatch)

    assert plotter._distance_axis_scale(-500.0, 500.0) == (1.0, "m")
    assert plotter._distance_axis_scale(-1500.0, 500.0) == (1e-3, "km")


def test_range_padding_applies_floor_in_display_units(monkeypatch) -> None:
    """Padding should use a 0.5-unit floor in display coordinates."""
    plotter = _load_plotter(monkeypatch)

    assert plotter._range_padding_for_scale(scale=1.0, span=2.0) == pytest.approx(0.5)
    assert plotter._range_padding_for_scale(scale=1e-3, span=20_000.0) == pytest.approx(1000.0)


def test_expand_heatmap_coords_only_expands_outer_cells(monkeypatch) -> None:
    """Heatmap coordinates should be expanded by half a cell at each outer edge."""
    plotter = _load_plotter(monkeypatch)

    expanded = plotter._expand_heatmap_coords(np.array([10.0, 20.0, 30.0]))

    np.testing.assert_allclose(expanded, np.array([5.0, 20.0, 35.0]))


def test_validate_btr_shapes_rejects_shape_mismatches(monkeypatch) -> None:
    """BTR validation should reject incompatible time-bearing-data combinations."""
    plotter = _load_plotter(monkeypatch)

    with pytest.raises(ValueError, match="data shape mismatch"):
        plotter._validate_btr_shapes(
            timesteps=np.array([1, 2]),
            steering_azimuths=np.array([0.0, 1.0, 2.0]),
            data=np.zeros((2, 2)),
        )


def test_validate_btr_shapes_rejects_non_numeric_bearings(monkeypatch) -> None:
    """Steering azimuths must be coercible to floats."""
    plotter = _load_plotter(monkeypatch)

    with pytest.raises(ValueError, match="must contain numeric values"):
        plotter._validate_btr_shapes(
            timesteps=np.array([1, 2]),
            steering_azimuths=np.array(["east", "west"], dtype=object),
            data=None,
        )


def test_validate_spectrogram_params_normalises_and_validates_inputs(monkeypatch) -> None:
    """Spectrogram parameter validation should normalise case and check limits."""
    plotter = _load_plotter(monkeypatch)

    fmt, y_lim = plotter._validate_spectrogram_params(
        sr=48_000,
        n_fft=1024,
        hop_length=256,
        y_lim=(100.0, 2000.0),
        yaxis_format=" khZ ",
    )

    assert fmt == "kHz"
    assert y_lim == (100.0, 2000.0)

    with pytest.raises(ValueError, match="hop_length must be less than or equal to n_fft"):
        plotter._validate_spectrogram_params(
            sr=48_000,
            n_fft=128,
            hop_length=256,
            y_lim=None,
            yaxis_format="Hz",
        )

    with pytest.raises(ValueError, match="y_lim must satisfy low < high"):
        plotter._validate_spectrogram_params(
            sr=48_000,
            n_fft=256,
            hop_length=128,
            y_lim=(5.0, 5.0),
            yaxis_format="Hz",
        )


def test_validate_spectrogram_render_params_checks_modes_and_limits(monkeypatch) -> None:
    """Spectrogram rendering validation should check mode/reference and z limits."""
    plotter = _load_plotter(monkeypatch)

    mode, reference, z_lim = plotter._validate_spectrogram_render_params(
        analysis_mode=" PSD ",
        db_reference=" absolute ",
        z_lim=(-50.0, 20.0),
    )

    assert mode == "psd"
    assert reference == "absolute"
    assert z_lim == (-50.0, 20.0)

    with pytest.raises(ValueError, match="analysis_mode must be one of"):
        plotter._validate_spectrogram_render_params(
            analysis_mode="wavelet",
            db_reference="peak",
            z_lim=None,
        )

    with pytest.raises(ValueError, match="db_reference must be one of"):
        plotter._validate_spectrogram_render_params(
            analysis_mode="stft",
            db_reference="linear",
            z_lim=None,
        )

    with pytest.raises(ValueError, match="z_lim must satisfy low < high"):
        plotter._validate_spectrogram_render_params(
            analysis_mode="stft",
            db_reference="peak",
            z_lim=(1.0, 1.0),
        )


def test_normalise_plotly_figsize_handles_inches_and_pixels(monkeypatch) -> None:
    """Small figure sizes should be treated as inches and larger ones as pixels."""
    plotter = _load_plotter(monkeypatch)

    assert plotter._normalise_plotly_figsize((12, 6)) == (1200, 600)
    assert plotter._normalise_plotly_figsize((640, 480)) == (640, 480)

    with pytest.raises(ValueError, match="figsize values must be positive"):
        plotter._normalise_plotly_figsize((0, 10))


def test_plot_spectrogram_builds_expected_axes(monkeypatch) -> None:
    """Spectrogram plotting should produce a heatmap with the requested axis labelling."""
    plotter = _load_plotter(monkeypatch)
    signal = np.sin(2.0 * np.pi * 440.0 * np.arange(4096) / 48_000.0)

    fig = plotter.plot_spectrogram(
        signal=signal,
        sr=48_000,
        n_fft=512,
        hop_length=128,
        y_lim=(0.0, 4000.0),
        yaxis_format="Hz",
        figsize=(8, 4),
    )

    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"
    assert fig.layout.xaxis.title.text == "Time (s)"
    assert fig.layout.yaxis.title.text == "Frequency (Hz)"
    assert fig.layout.width == 800
    assert fig.layout.height == 400


def test_plot_spectrogram_rejects_empty_signal(monkeypatch) -> None:
    """Empty signals should be rejected before attempting an STFT."""
    plotter = _load_plotter(monkeypatch)

    with pytest.raises(ValueError, match="signal is empty"):
        plotter.plot_spectrogram(signal=np.array([]), sr=48_000)


def test_plot_spectrogram_validates_row_and_col_arguments(monkeypatch) -> None:
    """Spectrogram plotting should reject inconsistent subplot targeting arguments."""
    plotter = _load_plotter(monkeypatch)
    signal = np.ones(1024)

    with pytest.raises(ValueError, match="can only be used when fig is supplied"):
        plotter.plot_spectrogram(signal=signal, sr=48_000, row=1)

    with pytest.raises(ValueError, match="must both be provided when fig is supplied"):
        plotter.plot_spectrogram(
            signal=signal,
            sr=48_000,
            fig=plotter.go.Figure(),
            row=1,
        )

    with pytest.raises(ValueError, match="row and col must be positive"):
        plotter.plot_spectrogram(
            signal=signal,
            sr=48_000,
            fig=plotter.go.Figure(),
            row=0,
            col=1,
        )


def test_plot_spectrogram_writes_into_subplot_cell(monkeypatch) -> None:
    """Spectrogram plotting should be able to draw into a provided subplot cell."""
    plotter = _load_plotter(monkeypatch)
    signal = np.sin(2.0 * np.pi * 220.0 * np.arange(2048) / 48_000.0)
    fig = plotter.make_subplots(rows=1, cols=2)

    returned_fig = plotter.plot_spectrogram(
        signal=signal,
        sr=48_000,
        n_fft=256,
        hop_length=64,
        yaxis_format="Hz",
        fig=fig,
        row=1,
        col=2,
    )

    assert returned_fig is fig
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"
    assert fig.layout.xaxis2.title.text == "Time (s)"
    assert fig.layout.yaxis2.title.text == "Frequency (Hz)"


def test_plot_spectrogram_supports_psd_absolute_and_colourbar_controls(monkeypatch) -> None:
    """PSD mode should support absolute dB plotting with explicit z-limits."""
    plotter = _load_plotter(monkeypatch)
    signal = np.sin(2.0 * np.pi * 440.0 * np.arange(4096) / 48_000.0)

    fig = plotter.plot_spectrogram(
        signal=signal,
        sr=48_000,
        n_fft=512,
        hop_length=128,
        yaxis_format="Hz",
        analysis_mode="psd",
        db_reference="absolute",
        z_lim=(-50.0, 20.0),
        showscale=False,
        colorbar_title="dB re 1 uPa^2/Hz",
    )

    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"
    assert fig.data[0].zmin == -50.0
    assert fig.data[0].zmax == 20.0
    assert fig.data[0].showscale is False


def _psd_heatmap(plotter, signal, sr):
    """Return the frequencies and the absolute PSD, in linear units, that the plot shows."""
    fig = plotter.plot_spectrogram(
        signal=signal,
        sr=sr,
        n_fft=256,
        hop_length=64,
        yaxis_format="Hz",
        analysis_mode="psd",
        db_reference="absolute",
    )
    return np.asarray(fig.data[0].y), 10 ** (np.asarray(fig.data[0].z) / 10)


def test_plot_spectrogram_psd_of_a_one_sided_tone_integrates_to_its_power(monkeypatch) -> None:
    """A one-sided tone of RMS 3 has a density that integrates to 9 over 0 Hz and above.

    Its real part alone, the pressure over ``sqrt(2)``, would integrate to 4.5.
    """
    plotter = _load_plotter(monkeypatch)
    sr = 8000
    tone = 3.0 * np.exp(2j * np.pi * 2000.0 * np.arange(4096) / sr)

    frequencies_hz, density = _psd_heatmap(plotter, tone, sr)

    assert frequencies_hz.min() == 0.0
    bin_width_hz = frequencies_hz[1] - frequencies_hz[0]
    np.testing.assert_allclose(density.sum(axis=0) * bin_width_hz, 9.0, rtol=1e-6)


def test_plot_spectrogram_psd_of_a_one_sided_tone_matches_its_real_pressure(monkeypatch) -> None:
    """A one-sided tone and the real pressure it stands for show the same density."""
    plotter = _load_plotter(monkeypatch)
    sr = 8000
    angle = 2.0 * np.pi * 2000.0 * np.arange(4096) / sr
    one_sided = 3.0 * np.exp(1j * angle)
    pressure = np.sqrt(2.0) * one_sided.real

    frequencies_hz, density = _psd_heatmap(plotter, one_sided, sr)
    pressure_frequencies_hz, pressure_density = _psd_heatmap(plotter, pressure, sr)

    # The real pressure's plot has one more row, at fs/2.
    np.testing.assert_array_equal(frequencies_hz, pressure_frequencies_hz[:-1])
    peak = pressure_density.max()
    np.testing.assert_allclose(density, pressure_density[:-1], atol=1e-6 * peak)


def test_plot_roc_and_pr_include_auc_in_trace_names(monkeypatch) -> None:
    """ROC and PR plots should label traces with their corresponding AUC values."""
    plotter = _load_plotter(monkeypatch)
    result = SimpleNamespace(
        label="Detector A",
        fpr=np.array([1.0, 0.0, 0.5]),
        tpr=np.array([1.0, 0.0, 0.75]),
        recall=np.array([1.0, 0.25, 0.75]),
        precision=np.array([0.5, 1.0, 0.6]),
        auc_roc=0.625,
        auc_pr=0.587,
    )

    roc_fig = plotter.plot_roc([result], show_diagonal=True, figsize=(600, 500))
    pr_fig = plotter.plot_pr([result], figsize=(600, 500))

    assert roc_fig.data[0].name == "Detector A (AUC=0.625)"
    assert roc_fig.data[1].name == "Random"
    np.testing.assert_allclose(roc_fig.data[0].x, np.array([0.0, 0.5, 1.0]))
    assert pr_fig.data[0].name == "Detector A (AUC=0.587)"
    np.testing.assert_allclose(pr_fig.data[0].x, np.array([0.25, 0.75, 1.0]))


def test_plot_roc_pr_builds_side_by_side_subplots(monkeypatch) -> None:
    """Combined ROC/PR plotting should reuse legend groups and optional diagonal."""
    plotter = _load_plotter(monkeypatch)
    result = SimpleNamespace(
        label="Detector B",
        fpr=np.array([0.5, 0.0]),
        tpr=np.array([0.75, 0.0]),
        recall=np.array([1.0, 0.25]),
        precision=np.array([0.5, 1.0]),
        auc_roc=0.5,
        auc_pr=0.375,
    )

    fig = plotter.plot_roc_pr([result], show_diagonal=True, figsize=(1100, 500))

    assert len(fig.data) == 3
    assert fig.data[0].legendgroup == "Detector B"
    assert fig.data[1].legendgroup == "Detector B"
    assert fig.data[1].showlegend is False
    assert fig.data[2].name == "Random"
    assert fig.layout.xaxis.title.text == "False Positive Rate"
    assert fig.layout.xaxis2.title.text == "Recall"


def test_plot_btr_validates_row_and_col_arguments(monkeypatch) -> None:
    """BTR plotting should reject inconsistent subplot targeting arguments."""
    plotter = _load_plotter(monkeypatch)
    timesteps = np.array([datetime(2026, 1, 1, 12, 0, 0)])
    steering = np.array([0.0])
    data = np.zeros((1, 1))

    with pytest.raises(ValueError, match="can only be used when fig is supplied"):
        plotter.plot_btr(
            timesteps=timesteps,
            steering_azimuths=steering,
            data=data,
            row=1,
        )

    with pytest.raises(ValueError, match="must both be provided when fig is supplied"):
        plotter.plot_btr(
            timesteps=timesteps,
            steering_azimuths=steering,
            data=data,
            fig=plotter.go.Figure(),
            row=1,
        )

    with pytest.raises(ValueError, match="row and col must be positive"):
        plotter.plot_btr(
            timesteps=timesteps,
            steering_azimuths=steering,
            data=data,
            fig=plotter.go.Figure(),
            row=0,
            col=1,
        )


def test_plot_world_uses_marker_for_stationary_platform(monkeypatch) -> None:
    """A stationary platform should render as a marker rather than a degenerate line."""
    plotter = _load_plotter(monkeypatch)
    stationary_state = SimpleNamespace(state_vector=np.array([0.0, 0.0, 0.0]))
    platform = SimpleNamespace(
        platform_history=[
            SimpleNamespace(host=SimpleNamespace(state=stationary_state)),
            SimpleNamespace(host=SimpleNamespace(state=stationary_state)),
        ]
    )
    truth_state = SimpleNamespace(state_vector=np.array([10.0, 0.0, 5.0]))
    truths = [[truth_state, truth_state]]

    fig = plotter.plot_world(truths=truths, platform=platform)

    assert fig.data[0].type == "scatter"
    assert fig.data[0].mode == "markers"
    assert fig.data[0].name == "Platform"


def test_plot_world_hovertemplate_omits_native_metres_when_scale_is_metres(
    monkeypatch,
) -> None:
    """Hover template should not repeat native-metre fields when display unit is already metres."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 0, 0, 0)
    state_a = SimpleNamespace(state_vector=np.array([0.0, 0.0, 0.0]), timestamp=t0)
    state_b = SimpleNamespace(state_vector=np.array([5.0, 0.0, 3.0]), timestamp=t0)
    platform = SimpleNamespace(
        platform_history=[
            SimpleNamespace(host=SimpleNamespace(state=state_a)),
            SimpleNamespace(host=SimpleNamespace(state=state_b)),
        ]
    )
    truth_state = SimpleNamespace(state_vector=np.array([10.0, 0.0, 5.0]), timestamp=t0)
    truths = [[truth_state, truth_state]]

    fig = plotter.plot_world(truths=truths, platform=platform)

    platform_trace = next(t for t in fig.data if t.name == "Platform")
    truth_trace = next(t for t in fig.data if t.name == "Truth")

    assert "customdata[1]" not in platform_trace.hovertemplate
    assert "customdata[2]" not in platform_trace.hovertemplate
    assert "customdata[0]" in platform_trace.hovertemplate
    assert "customdata[1]" not in truth_trace.hovertemplate
    assert "customdata[2]" not in truth_trace.hovertemplate
    assert "customdata[0]" in truth_trace.hovertemplate
    assert platform_trace.customdata.shape[1] == 3
    assert truth_trace.customdata.shape[1] == 3


def test_plot_world_hovertemplate_uses_km_unit_when_scale_is_km(
    monkeypatch,
) -> None:
    """Hover template should display coordinates in km when the scene exceeds 1 km."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 0, 0, 0)
    # Coordinates > 1000 m trigger km display scale.
    state_a = SimpleNamespace(state_vector=np.array([0.0, 0.0, 0.0]), timestamp=t0)
    state_b = SimpleNamespace(state_vector=np.array([2000.0, 0.0, 1500.0]), timestamp=t0)
    platform = SimpleNamespace(
        platform_history=[
            SimpleNamespace(host=SimpleNamespace(state=state_a)),
            SimpleNamespace(host=SimpleNamespace(state=state_b)),
        ]
    )
    truth_state = SimpleNamespace(state_vector=np.array([3000.0, 0.0, 2000.0]), timestamp=t0)
    truths = [[truth_state, truth_state]]

    fig = plotter.plot_world(truths=truths, platform=platform)

    platform_trace = next(t for t in fig.data if t.name == "Platform")
    truth_trace = next(t for t in fig.data if t.name == "Truth")

    assert "km" in platform_trace.hovertemplate
    assert "customdata[0]" in platform_trace.hovertemplate
    assert "customdata[1]" not in platform_trace.hovertemplate
    assert "km" in truth_trace.hovertemplate
    assert "customdata[0]" in truth_trace.hovertemplate
    assert "customdata[1]" not in truth_trace.hovertemplate


def test_plot_world_adds_direction_arrows_for_moving_elements(monkeypatch) -> None:
    """Arrow marker traces should be added at the last position of each moving element."""
    plotter = _load_plotter(monkeypatch)
    # Platform moves due East: dx > 0, dy == 0 → plotly angle == 90°.
    state_a = SimpleNamespace(state_vector=np.array([0.0, 0.0, 0.0]))
    state_b = SimpleNamespace(state_vector=np.array([10.0, 0.0, 0.0]))
    platform = SimpleNamespace(
        platform_history=[
            SimpleNamespace(host=SimpleNamespace(state=state_a)),
            SimpleNamespace(host=SimpleNamespace(state=state_b)),
        ]
    )
    # Truth moves due North: dx == 0, dy > 0 → plotly angle == 0°.
    truth_a = SimpleNamespace(state_vector=np.array([50.0, 0.0, 0.0]))
    truth_b = SimpleNamespace(state_vector=np.array([50.0, 0.0, 10.0]))
    truths = [[truth_a, truth_b]]

    fig = plotter.plot_world(truths=truths, platform=platform)

    annotations = fig.layout.annotations
    assert len(annotations) == 2, "expected one direction annotation per moving element"

    # Platform moves due East: base at (10, 0), tip at x > 10, y == 0.
    platform_ann = next(a for a in annotations if a.arrowcolor == "black")
    assert float(platform_ann.ax) == pytest.approx(10.0)
    assert float(platform_ann.ay) == pytest.approx(0.0)
    assert float(platform_ann.x) > 10.0
    assert float(platform_ann.y) == pytest.approx(0.0)

    # Truth moves due North: base at (50, 10), tip at x == 50, y > 10.
    truth_ann = next(a for a in annotations if a.arrowcolor != "black")
    assert float(truth_ann.ax) == pytest.approx(50.0)
    assert float(truth_ann.ay) == pytest.approx(10.0)
    assert float(truth_ann.x) == pytest.approx(50.0)
    assert float(truth_ann.y) > 10.0


def test_plot_world_rejects_empty_platform_history(monkeypatch) -> None:
    """World plotting should fail clearly when no platform states are available."""
    plotter = _load_plotter(monkeypatch)
    platform = SimpleNamespace(platform_history=[])

    with pytest.raises(ValueError, match="platform.platform_history is empty"):
        plotter.plot_world(truths=[], platform=platform)


def test_plot_world_rejects_bathymetry_without_get_grid(monkeypatch) -> None:
    """Bathymetry overlays must provide the expected gridding method."""
    plotter = _load_plotter(monkeypatch)
    stationary_state = SimpleNamespace(state_vector=np.array([0.0, 0.0, 0.0]))
    platform = SimpleNamespace(
        platform_history=[SimpleNamespace(host=SimpleNamespace(state=stationary_state))]
    )
    truths = [[SimpleNamespace(state_vector=np.array([10.0, 0.0, 5.0]))]]

    with pytest.raises(ValueError, match="must provide get_grid"):
        plotter.plot_world(truths=truths, platform=platform, bathymetry=object())


def test_plot_btr_inserts_gap_for_wrapped_truth_line(monkeypatch) -> None:
    """Wrapped truth bearings should insert a ``None`` gap instead of drawing across the plot."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    t1 = datetime(2026, 1, 1, 12, 1, 0)
    truth = [
        SimpleNamespace(state_vector=np.array([np.deg2rad(179.0)]), timestamp=t0),
        SimpleNamespace(state_vector=np.array([np.deg2rad(-179.0)]), timestamp=t1),
    ]

    fig = plotter.plot_btr(
        timesteps=np.array([t0, t1]),
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.zeros((2, 2)),
        truths=[truth],
    )

    truth_trace = fig.data[-1]
    assert truth_trace.name == "Truth"
    assert list(truth_trace.x) == [179.0, None, -179.0]


def test_plot_btr_wraps_detection_bearings_and_splits_wrapped_track(monkeypatch) -> None:
    """Detection markers should wrap cleanly and wrapped tracks should insert a gap."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    t1 = datetime(2026, 1, 1, 12, 1, 0)
    detections = [
        SimpleNamespace(state_vector=np.array([np.deg2rad(181.0)]), timestamp=t0),
        SimpleNamespace(state_vector=np.array([np.deg2rad(-181.0)]), timestamp=t1),
    ]
    track = [
        SimpleNamespace(mean=np.array([np.deg2rad(179.0)]), timestamp=t0),
        SimpleNamespace(mean=np.array([np.deg2rad(-179.0)]), timestamp=t1),
    ]

    fig = plotter.plot_btr(
        timesteps=np.array([t0, t1]),
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.zeros((2, 2)),
        detections=detections,
        tracks=[track],
    )

    detection_trace = fig.data[1]
    track_trace = fig.data[2]
    assert detection_trace.name == "Detection"
    assert list(detection_trace.x) == [-179.0, 179.0]
    assert track_trace.name == "Track"
    assert list(track_trace.x) == [179.0, None, -179.0]


def test_plot_btr_plots_particle_track_at_its_mean(monkeypatch) -> None:
    """A particle state's track point should sit at its mean, not fail on its particle array."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    particles = np.deg2rad([[10.0, 20.0, 30.0]])
    track = [
        SimpleNamespace(state_vector=particles, mean=particles.mean(axis=1), timestamp=t0),
    ]

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.zeros((1, 2)),
        tracks=[track],
    )

    assert list(fig.data[1].x) == pytest.approx([20.0])


def test_plot_btr_groups_multiple_tracks_and_truths_in_legend(monkeypatch) -> None:
    """Multiple track and truth overlays should share legend groups with one group title."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    t1 = datetime(2026, 1, 1, 12, 1, 0)
    tracks = [
        [
            SimpleNamespace(mean=np.array([np.deg2rad(10.0)]), timestamp=t0),
            SimpleNamespace(mean=np.array([np.deg2rad(20.0)]), timestamp=t1),
        ],
        [
            SimpleNamespace(mean=np.array([np.deg2rad(-10.0)]), timestamp=t0),
            SimpleNamespace(mean=np.array([np.deg2rad(-20.0)]), timestamp=t1),
        ],
    ]
    truths = [
        [
            SimpleNamespace(state_vector=np.array([np.deg2rad(30.0)]), timestamp=t0),
            SimpleNamespace(state_vector=np.array([np.deg2rad(35.0)]), timestamp=t1),
        ],
        [
            SimpleNamespace(state_vector=np.array([np.deg2rad(-30.0)]), timestamp=t0),
            SimpleNamespace(state_vector=np.array([np.deg2rad(-35.0)]), timestamp=t1),
        ],
    ]

    fig = plotter.plot_btr(
        timesteps=np.array([t0, t1]),
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.zeros((2, 2)),
        tracks=tracks,
        truths=truths,
    )

    track_one = fig.data[1]
    track_two = fig.data[2]
    truth_one = fig.data[3]
    truth_two = fig.data[4]
    assert track_one.name == "Track 1"
    assert track_two.name == "Track 2"
    assert track_one.legendgroup == "tracks"
    assert track_two.legendgroup == "tracks"
    assert track_one.legendgrouptitle.text == "Tracks"
    assert truth_one.name == "Truth 1"
    assert truth_two.name == "Truth 2"
    assert truth_one.legendgroup == "truths"
    assert truth_two.legendgroup == "truths"
    assert truth_one.legendgrouptitle.text == "Ground Truths"


def test_plot_btr_accepts_custom_color_limits(monkeypatch) -> None:
    """BTR heatmaps should honor explicitly provided color scale bounds."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    t1 = datetime(2026, 1, 1, 12, 1, 0)

    fig = plotter.plot_btr(
        timesteps=np.array([t0, t1]),
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.array([[0.0, 5.0], [10.0, 15.0]]),
        cmin=-10.0,
        cmax=20.0,
    )

    heatmap = fig.data[0]
    assert heatmap.zmin == -10.0
    assert heatmap.zmax == 20.0


def test_plot_btr_puts_the_newest_scan_at_the_top(monkeypatch) -> None:
    """Time increases up a BTR, as on a waterfall display where new scans enter at the top."""
    plotter = _load_plotter(monkeypatch)
    times = np.array([datetime(2026, 1, 1, 12, minute, 0) for minute in (0, 1, 2)])

    fig = plotter.plot_btr(
        timesteps=times,
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.arange(6.0).reshape(3, 2),
    )

    # A Plotly axis runs from range[0] at the bottom to range[1] at the top.
    bottom, top = fig.layout.yaxis.range
    assert (bottom, top) == (times[0], times[-1])
    assert fig.layout.yaxis.autorange is False
    # Each row keeps its own time, so the heatmap is flipped with the axis, not relabelled.
    assert list(fig.data[0].y) == list(times)
    np.testing.assert_array_equal(fig.data[0].z, np.arange(6.0).reshape(3, 2))


def test_plot_btr_in_a_subplot_puts_the_newest_scan_at_the_top(monkeypatch) -> None:
    """The orientation is the same when the BTR is drawn into a subplot cell."""
    plotter = _load_plotter(monkeypatch)
    times = np.array([datetime(2026, 1, 1, 12, minute, 0) for minute in (0, 1, 2)])
    fig = plotter.make_subplots(rows=1, cols=2)

    plotter.plot_btr(
        timesteps=times,
        steering_azimuths=np.array([-180.0, 180.0]),
        data=np.arange(6.0).reshape(3, 2),
        fig=fig,
        row=1,
        col=2,
    )

    bottom, top = fig.layout.yaxis2.range
    assert (bottom, top) == (times[0], times[-1])
    assert fig.layout.yaxis.range is None  # the other cell is left alone


def test_plot_btr_rejects_invalid_color_limits(monkeypatch) -> None:
    """BTR color scale bounds should be finite and ordered when both are provided."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    timesteps = np.array([t0])
    steering = np.array([0.0])
    data = np.array([[1.0]])

    with pytest.raises(ValueError, match="cmin must be less than cmax"):
        plotter.plot_btr(
            timesteps=timesteps,
            steering_azimuths=steering,
            data=data,
            cmin=1.0,
            cmax=1.0,
        )

    with pytest.raises(ValueError, match="cmax must be finite"):
        plotter.plot_btr(
            timesteps=timesteps,
            steering_azimuths=steering,
            data=data,
            cmax=np.inf,
        )


def _heading_platform(headings_deg: dict) -> SimpleNamespace:
    """Fake platform whose heading (azimuth, degrees) is looked up by timestamp."""

    def get_platform_state_at(timestamp):
        if timestamp not in headings_deg:
            return None
        heading_rad = np.deg2rad(headings_deg[timestamp])
        return SimpleNamespace(host=SimpleNamespace(heading_rad=heading_rad))

    return SimpleNamespace(get_platform_state_at=get_platform_state_at)


def test_plot_btr_true_bearings_reorder_the_heatmap_and_convert_overlays(monkeypatch) -> None:
    """True bearings are clockwise from north: azimuth 90 (north) is 000, azimuth 0 (east) 090."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    steering = np.array([-180.0, -90.0, 0.0, 90.0, 180.0])
    data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    detections = [SimpleNamespace(state_vector=np.array([0.0]), timestamp=t0)]

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=steering,
        data=data,
        detections=detections,
        bearing_convention="true",
    )

    heatmap = fig.data[0]
    # 90 -> 000, 0 -> 090, -90 -> 180, -180 and 180 -> 270 (one kept).
    assert list(heatmap.x) == [0.0, 90.0, 180.0, 270.0]
    assert list(heatmap.z[0]) == [4.0, 3.0, 2.0, 1.0]
    assert list(fig.data[1].x) == [90.0]
    assert fig.layout.xaxis.title.text == "True bearing (°, clockwise from north)"
    assert list(fig.layout.xaxis.range) == [0.0, 360.0]
    # Labelled every 30 degrees from 000; the right-hand edge is 000 again, so it is unlabelled.
    assert list(fig.layout.xaxis.ticktext) == [f"{b:03d}" for b in range(0, 360, 30)]
    assert fig.layout.xaxis.minor.dtick == 10.0


def test_plot_btr_relative_bearings_follow_the_platform_heading(monkeypatch) -> None:
    """Relative bearings are clockwise from the heading, so a turn moves a fixed source."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    t1 = datetime(2026, 1, 1, 12, 1, 0)
    platform = _heading_platform({t0: 90.0, t1: 0.0})  # heading north, then east
    steering = np.arange(-180.0, 180.0, 90.0)
    data = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])  # a source due east
    detections = [
        SimpleNamespace(state_vector=np.array([0.0]), timestamp=t0),
        SimpleNamespace(state_vector=np.array([0.0]), timestamp=t1),
    ]

    fig = plotter.plot_btr(
        timesteps=np.array([t0, t1]),
        steering_azimuths=steering,
        data=data,
        detections=detections,
        bearing_convention="relative",
        platform=platform,
    )

    heatmap = fig.data[0]
    # Heading north, east is to starboard (090); heading east, it is dead ahead (000).
    assert list(fig.data[1].x) == [90.0, 0.0]
    peak_bearings = [heatmap.x[int(np.argmax(row))] for row in heatmap.z]
    assert peak_bearings == [90.0, 0.0]
    assert fig.layout.xaxis.title.text == "Relative bearing (°, clockwise from heading)"


def test_validate_btr_shapes_accepts_one_grid_per_timestep(monkeypatch) -> None:
    """A (time, beam) grid needs one row per timestep, matching the data's beams."""
    plotter = _load_plotter(monkeypatch)
    timesteps = np.array([1, 2])

    _, steering, _ = plotter._validate_btr_shapes(timesteps, np.zeros((2, 3)), np.zeros((2, 3)))

    assert steering.shape == (2, 3)
    with pytest.raises(ValueError, match="one non-empty row per timestep"):
        plotter._validate_btr_shapes(timesteps, np.zeros((3, 3)), None)


@pytest.mark.parametrize("convention", ["mathematical", "true"])
def test_plot_btr_constant_per_timestep_grid_matches_the_fixed_grid(
    monkeypatch, convention
) -> None:
    """Resampling a grid that never turns gives back the fixed grid's heatmap."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    timesteps = np.array([t0, t0 + timedelta(minutes=1)])
    steering = np.arange(-180.0, 180.0, 30.0)
    data = np.arange(24.0).reshape(2, 12)

    fixed = plotter.plot_btr(timesteps, steering, data, bearing_convention=convention).data[0]
    per_row = plotter.plot_btr(
        timesteps, np.tile(steering, (2, 1)), data, bearing_convention=convention
    ).data[0]

    # A resampled full circle repeats its first column at the far edge (180, or 360 = 000).
    def wrap(x):
        return x % 360.0 if convention == "true" else (x + 180.0) % 360.0 - 180.0

    fixed_z = dict(zip(np.round(fixed.x, 6), np.asarray(fixed.z).T, strict=True))
    for x, column in zip(np.round(per_row.x, 6), np.asarray(per_row.z).T, strict=True):
        np.testing.assert_allclose(column, fixed_z[wrap(x)])


def test_plot_btr_places_each_row_at_its_own_bearings(monkeypatch) -> None:
    """With a grid that turns, beam 0's power is plotted where beam 0 pointed that scan."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    timesteps = np.array([t0, t0 + timedelta(minutes=1)])
    base = np.arange(-180.0, 180.0, 30.0)
    steering = np.vstack([base, base + 60.0])  # the array turned by two beams
    data = np.zeros((2, 12))
    data[:, 0] = 1.0  # beam 0 is loud in both scans

    heatmap = plotter.plot_btr(timesteps, steering, data).data[0]

    peak_bearings = [heatmap.x[int(np.argmax(row))] for row in np.asarray(heatmap.z)]
    assert peak_bearings == [-180.0, -120.0]


@pytest.mark.parametrize("convention", ["mathematical", "true"])
def test_plot_btr_turning_full_circle_keeps_the_full_circle_axis(monkeypatch, convention) -> None:
    """A full-circle grid that turns still spans 360 degrees from the usual start.

    Long straight legs pile the pooled bearings up in tight clusters, so an ordinary gap
    between beams looks like the edge of a partial arc; each row on its own is a full circle.
    """
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    base = np.arange(-180.0, 180.0, 10.0) + 0.37  # an axis off the round bearings
    # Straight legs with slight drift either side of a 45 degree turn.
    turns = np.concatenate(
        [1e-4 * np.arange(40), np.linspace(0.1, 44.9, 8), 45.0 + 1e-4 * np.arange(40)]
    )
    steering = np.array([base - turn for turn in turns])
    timesteps = np.array([t0 + timedelta(seconds=i) for i in range(turns.size)])

    fig = plotter.plot_btr(
        timesteps, steering, np.ones(steering.shape), bearing_convention=convention
    )

    expected = [-180.0, 180.0] if convention == "mathematical" else [0.0, 360.0]
    assert list(fig.layout.xaxis.range) == expected


def test_plot_btr_relative_full_circle_through_a_turn_spans_360(monkeypatch) -> None:
    """A fixed full-circle grid viewed relative to a turning heading still spans 000-360.

    The relative view pooled its rows the same way before per-timestep grids existed, so a
    turn shifted its axis too.
    """
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    turns = np.concatenate(
        [1e-4 * np.arange(40), np.linspace(0.1, 44.9, 8), 45.0 + 1e-4 * np.arange(40)]
    )
    timesteps = np.array([t0 + timedelta(seconds=i) for i in range(turns.size)])
    headings = {t: 20.37 - turn for t, turn in zip(timesteps, turns, strict=True)}
    platform = _heading_platform(headings)
    steering = np.arange(-180.0, 180.0, 1.0)

    fig = plotter.plot_btr(
        timesteps,
        steering,
        np.ones((timesteps.size, steering.size)),
        bearing_convention="relative",
        platform=platform,
    )

    assert list(fig.layout.xaxis.range) == [0.0, 360.0]


def test_plot_btr_half_plane_uses_only_the_arc_it_spans(monkeypatch) -> None:
    """A starboard-only grid (azimuths -180 to 0) spans true bearings 090 to 270, not 000-360."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    steering = np.linspace(-180.0, 0.0, 19)

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=steering,
        data=np.zeros((1, steering.size)),
        bearing_convention="true",
    )

    assert list(fig.layout.xaxis.range) == [90.0, 270.0]


def test_plot_btr_narrow_arcs_are_labelled_every_10_degrees(monkeypatch) -> None:
    """An arc of 90 degrees or less has room for 10 degree labels, so needs no minor ticks."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    steering = np.linspace(-60.0, 0.0, 61)  # true bearings 090 to 150

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=steering,
        data=np.zeros((1, steering.size)),
        bearing_convention="true",
    )

    assert list(fig.layout.xaxis.ticktext) == [f"{b:03d}" for b in range(90, 151, 10)]
    assert fig.layout.xaxis.minor.dtick is None


def test_plot_btr_arc_across_north_is_labelled_modulo_360(monkeypatch) -> None:
    """An arc through north runs past 360 on the axis but is labelled 000 there."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    steering = np.linspace(0.0, 180.0, 19)  # true bearings 090 back through 000 to 270
    detections = [SimpleNamespace(state_vector=np.array([np.deg2rad(90.0)]), timestamp=t0)]

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=steering,
        data=np.zeros((1, steering.size)),
        detections=detections,
        bearing_convention="true",
    )

    xaxis = fig.layout.xaxis
    assert list(xaxis.range) == [270.0, 450.0]
    assert dict(zip(xaxis.tickvals, xaxis.ticktext, strict=True))[360.0] == "000"
    assert list(fig.data[1].x) == [360.0]  # due north sits mid-arc, not at the edge


def test_plot_btr_defaults_to_the_mathematical_convention(monkeypatch) -> None:
    """By default the axis and overlays keep the input azimuths, and the title says so."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    steering = np.array([-180.0, 0.0, 180.0])
    detections = [SimpleNamespace(state_vector=np.array([np.deg2rad(45.0)]), timestamp=t0)]

    fig = plotter.plot_btr(
        timesteps=np.array([t0]),
        steering_azimuths=steering,
        data=np.zeros((1, 3)),
        detections=detections,
    )

    assert list(fig.data[0].x) == [-180.0, 0.0, 180.0]
    assert list(fig.data[1].x) == [45.0]
    assert fig.layout.xaxis.title.text == "Bearing (°, anticlockwise from +x)"
    assert list(fig.layout.xaxis.range) == [-180.0, 180.0]


def test_plot_btr_rejects_bad_bearing_conventions(monkeypatch) -> None:
    """Unknown conventions, relative without a platform, and missing headings all raise."""
    plotter = _load_plotter(monkeypatch)
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    common = dict(timesteps=np.array([t0]), steering_azimuths=np.array([0.0, 90.0]))

    with pytest.raises(ValueError, match="bearing_convention must be"):
        plotter.plot_btr(**common, bearing_convention="compass")
    with pytest.raises(ValueError, match="bearing_convention must be"):
        plotter.plot_btr(**common, bearing_convention=None)
    with pytest.raises(ValueError, match="needs a platform"):
        plotter.plot_btr(**common, bearing_convention="relative")
    with pytest.raises(ValueError, match="no state at"):
        plotter.plot_btr(**common, bearing_convention="relative", platform=_heading_platform({}))

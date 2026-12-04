"""
==============================
Processing SWellEx-96 HLA Data
==============================

Plays a SWellEx-96 (https://swellex96.ucsd.edu) horizontal line array recording through
beamforming and detection with
:class:`~bluepebble.simulator.RecordedPassiveSonarArraySimulator`. It plots the source
tracks, a spectrogram of one element, and bearing-time records for four bands with the
true bearings and detections.

Download the data first with ``download_swellex96.py`` in this folder.
"""  # noqa: D205, D212, D400, D415

# %%
# Imports
# -------
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bluepebble.detector import BandDetector, CACFARDetector, MultibandPassiveSonarDetector
from bluepebble.plotter import apply_shared_colourscale, plot_btr, plot_spectrogram, plot_world
from bluepebble.reader import SWellExEvent, bearing_ground_truth_path
from bluepebble.sigproc import (
    FULL_CIRCLE,
    DelayAndSumBeamformer,
    FrequencyBand,
    MinimumVarianceDistortionlessResponseBeamformer,
    SteeringCalculator,
)
from bluepebble.simulator import RecordedPassiveSonarArraySimulator

# %%
# Settings
# --------
DATA_ROOT = Path(__file__).resolve().parent.parent / "SWellEx96"
FIGURE_DIR = Path(__file__).resolve().parent.parent / "SWellEx96_figs"
EVENT = "S59"  # "S5" or "S59"
ARRAY = "south"  # "north" or "south"

QUICK_RUN = True  # process only the first 10 minutes, to check the setup
SAVE_FIGURES = False  # write PNGs to FIGURE_DIR/<event>/<array>/
SHOW_FIGURES = True  # also open each figure

# Bands to beamform, in Hz. The two lower ones hold the projected tones; the upper two hold
# mainly ship noise, up to the recorder's anti-alias roll-off at about 1.55 kHz.
BANDS_HZ = [(50.0, 200.0), (200.0, 400.0), (400.0, 800.0), (800.0, 1500.0)]
SNAPSHOT_S = 5.0
NUM_BEAMS = 360
BEAMFORMER = "das"
NFFT = 2048  # STFT window, in samples at 3276.8 Hz; MVDR needs 2048 on these arrays
OVERLAP = 1024
CFAR_THRESHOLDS = [3.0, 3.0, 1.9, 1.5]  # one per band


def save(figure: go.Figure, name: str) -> None:
    """Write a figure as a PNG and show it, as the settings ask."""
    if SAVE_FIGURES:
        path = FIGURE_DIR / EVENT / ARRAY / f"{EVENT}_{ARRAY}_{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.write_image(path, scale=2)
        print(f"  wrote {path}")
    if SHOW_FIGURES:
        figure.show()


def name_truths(figure: go.Figure, labels: list[str]) -> None:
    """Rename the plotters' "Truth N" traces after the sources they show."""
    names = {"Truth": labels[0], **{f"Truth {i + 1}": label for i, label in enumerate(labels)}}
    for trace in figure.data:
        if trace.legendgroup == "truths" and trace.name in names:
            trace.name = names[trace.name]


# %%
# Loading the Event
# -----------------
#
# :class:`~bluepebble.reader.SWellExEvent` assembles the calibrated recording (in
# micropascals), the array at its surveyed element positions, the CTD sound-speed profile,
# and ground truth from the Sproul's GPS. Both projectors are towed by the Sproul, so they
# share one track; Event S59 adds a surface ship crossing between the arrays.
event = SWellExEvent(DATA_ROOT, EVENT, ARRAY)
recording = event.recording
duration_s = 600.0 if QUICK_RUN else recording.duration_s
title = f"SWellEx-96 {EVENT}, {event.array_info.name}"
array_depth_m = float(-np.mean(event.element_positions_m[2]))

print(event)
print(f"  start          {event.start_time:%Y-%m-%d %H:%M:%S} UTC, {duration_s:.0f} s processed")
print(f"  elements       {event.element_numbers.tolist()}")
print(f"  sound speed    {float(event.ssp.calculate(-array_depth_m)):.1f} m/s at the array")
print(f"  Sproul track   {event.sproul_track.label}")

# %%
# Plan View
# ---------
#
# The Sproul's track and the S59 interferer's, with the array's elements marked.
paths = event.ground_truth_paths(np.arange(0.0, duration_s, 10.0))
# The deep and shallow sources share a track, so one line is drawn for both.
tracks = [paths[0]] + paths[2:]
track_labels = ["R/V Sproul"] + [path.metadata["label"] for path in paths[2:]]

plan = plot_world(truths=tracks, platform=event.array, figsize=(600, 600))
name_truths(plan, track_labels)
# plot_world draws in kilometres once the scene is a kilometre or more across.
scale = 1e-3 if "km" in plan.layout.xaxis.title.text else 1.0
elements = event.element_positions_m
plan.add_trace(
    go.Scatter(
        x=elements[0] * scale,
        y=elements[1] * scale,
        mode="markers",
        marker=dict(size=4, color="black"),
        name="HLA elements",
    )
)
plan.update_layout(title=dict(text=f"{title}: source tracks and array", x=0.5))
save(plan, "plan_view")

# %%
# Spectrogram of One Element
# --------------------------
#
# The power spectral density at element 1. The horizontal lines are the projected tones,
# the broad band that rises and falls is the Sproul's own noise as it passes the array, and
# the strong energy below 50 Hz is the shallow-water ambient noise.
# Read a minute at a time, keeping only element 1, rather than every channel at once.
element = np.concatenate(
    [recording.read_seconds(start_s, 60.0)[0] for start_s in np.arange(0.0, duration_s, 60.0)]
)
spectrogram = plot_spectrogram(
    element - element.mean(),
    sr=recording.sample_rate_hz,
    n_fft=4096,
    hop_length=4096,
    analysis_mode="psd",
    db_reference="absolute",
    yaxis_format="Hz",
    colorbar_title="PSD (dB re 1 uPa^2/Hz)",
    figsize=(800, 600),
)
# Average the 1.25 s frames in tens (Welch averaging), which steadies the noise estimate and
# keeps the heatmap small enough to export: a whole event has millions of frames x bins.
heatmap = spectrogram.data[0]
num_blocks = len(heatmap.x) // 10
power = 10.0 ** (np.asarray(heatmap.z)[:, : num_blocks * 10] / 10.0)
level_db = 10.0 * np.log10(power.reshape(len(heatmap.y), num_blocks, 10).mean(axis=2))
heatmap.update(
    z=level_db,
    x=np.asarray(heatmap.x)[: num_blocks * 10].reshape(num_blocks, 10).mean(axis=1),
    zmin=np.percentile(level_db, 5.0),
    zmax=np.percentile(level_db, 99.5),
)
spectrogram.update_layout(
    title=dict(text=f"{title}: element 1 spectrogram", x=0.5), template="plotly_white"
)
save(spectrogram, "spectrogram")

# %%
# Beamforming and Detection
# -------------------------
#
# The recording is played back in snapshots. Each is beamformed (delay-and-sum or MVDR, as
# set above) into the four bands, steered at the sound speed at the array
# (``SteeringCalculator`` takes it at sensor 0's depth). A line array can barely tell a
# source from its mirror image across the array's axis, so each source shows a fainter
# image on the BTRs. The whole circle is steered: ``mirror_half_plane`` would copy each
# beam from its mirror partner, which these arrays' bow (about 13 m, several wavelengths at
# 400 Hz) makes wrong by tens of degrees.
#
# Each band has a CA-CFAR detector with its own fixed threshold factor.
bands = [
    FrequencyBand(label=f"{low:g}-{high:g} Hz", fmin=low, fmax=high) for low, high in BANDS_HZ
]
steering = SteeringCalculator(
    ssp=event.ssp, steering_sector_rad=FULL_CIRCLE, num_beams=NUM_BEAMS, frame="world"
)
stft = dict(sampling_rate_hz=recording.sample_rate_hz, nfft=NFFT, overlap=OVERLAP, bands=bands)
if BEAMFORMER == "das":
    beamformer = DelayAndSumBeamformer(domain="broadband_power", **stft)
elif BEAMFORMER == "mvdr":
    beamformer = MinimumVarianceDistortionlessResponseBeamformer(**stft)
else:
    raise ValueError(f'BEAMFORMER must be "das" or "mvdr", not {BEAMFORMER!r}')
simulator = RecordedPassiveSonarArraySimulator(
    recording=recording,
    array=event.array,
    beamformer=beamformer,
    steering_calculator=steering,
    snapshot_duration_s=SNAPSHOT_S,
    num_snapshots=int(duration_s // SNAPSHOT_S),
)
band_detectors = {
    band.label: BandDetector(
        detector=CACFARDetector(
            num_guard_cells=8,
            num_training_cells=32,
            threshold_factor=threshold,
            peak_distance=10,
        )
    )
    for band, threshold in zip(bands, CFAR_THRESHOLDS, strict=True)
}
detector = MultibandPassiveSonarDetector(
    band_detectors=band_detectors, sensor_data_gen=simulator.sensor_data_gen()
)
detections = [
    detection
    for _, detection_set in detector.detections_gen(
        progress_bar=True, total_timesteps=len(simulator)
    )
    for detection in detection_set
]

timestamps = simulator.snapshot_timestamps()
snr_by_band = detector.reported_snr_history
# The grid is fixed in the world frame, so every snapshot has the same bearings.
bearings_deg = np.rad2deg(detector.steering_bearings_history[0])

# %%
# True Bearings
# -------------
#
# The source tracks seen from the array, at the snapshot times.
snapshot_paths = event.ground_truth_paths(simulator.snapshot_times_s() + SNAPSHOT_S / 2.0)
bearing_truths = [
    bearing_ground_truth_path(event.array, path, timestamps)
    for path in [snapshot_paths[0]] + snapshot_paths[2:]
]

# %%
# Bearing-Time Records
# --------------------
#
# One row per band. The left column is the beamformed SNR alone; the right adds the true
# bearings (dashed) and the detections. Bearings are true bearings, clockwise from north.
figure = make_subplots(
    rows=len(bands),
    cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    horizontal_spacing=0.05,
    vertical_spacing=0.04,
    subplot_titles=[
        text for band in bands for text in (band.label, f"{band.label}, truth and detections")
    ],
)
print(f"{len(timestamps)} snapshots")
for row, band in enumerate(bands, start=1):
    band_detections = [d for d in detections if d.metadata["band"] == band.label]
    print(f"  {band.label:14s} {len(band_detections):5d} detections")
    for col, overlays in ((1, {}), (2, {"truths": bearing_truths, "detections": band_detections})):
        plot_btr(
            timesteps=timestamps,
            steering_azimuths=bearings_deg,
            data=snr_by_band[band.label],
            bearing_convention="true",
            fig=figure,
            row=row,
            col=col,
            **overlays,
        )
name_truths(figure, track_labels)
apply_shared_colourscale(
    figure, zmin=0.0, colorbar=dict(title=dict(text="SNR (dB)", side="right"), len=1.0)
)
figure.update_xaxes(title_text="", showticklabels=False)
figure.update_xaxes(title_text="Bearing (deg)", showticklabels=True, row=len(bands))
figure.update_yaxes(title_text="", showticklabels=False, col=2)
figure.update_layout(
    title=dict(text=f"{title}: bearing-time records ({BEAMFORMER.upper()})", x=0.5),
    template="plotly_white",
    autosize=True,
    width=None,
    height=int(np.clip(260 * len(bands), 700, 2200)),
    legend=dict(x=0.5, y=-0.04, xanchor="center", yanchor="top", orientation="h"),
)
save(figure, f"btr_{BEAMFORMER}")

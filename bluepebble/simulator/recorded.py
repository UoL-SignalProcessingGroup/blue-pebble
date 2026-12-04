"""Play a recording through the same beamforming and detection as a simulation.

:class:`RecordedPassiveSonarArraySimulator` yields the same ``(timestamp, {sensor_data})``
batches as the propagation-model simulators, so detectors and plots run unchanged on a
recording. It reads any :class:`~bluepebble.reader.SonarRecording`, so a new dataset only
needs a decoder in :mod:`bluepebble.reader`.
"""

import math
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from stonesoup.base import Property

from ..reader.base import SonarRecording
from .base import SensorBatch, _PassiveSensorDataSimulatorBase

FloatArray: TypeAlias = NDArray[np.floating[Any]]


class RecordedPassiveSonarArraySimulator(_PassiveSensorDataSimulatorBase):
    """Yield beamformed snapshots of a recorded passive-sonar array.

    Each fixed-length snapshot is beamformed against the array at the snapshot's centre.
    The real samples are played back unchanged, so ``noise_model`` is not accepted.

    Parameters
    ----------
    recording : SonarRecording
        The samples to play back, e.g. a :class:`~bluepebble.reader.SIORecording`.
    array : SensorArray
        The array that made the recording, mounted on a platform. Its sensors must match
        the played-back channels one for one, in order.
    beamformer : Beamformer, optional
        Beamforming algorithm. Without one, snapshots carry the raw signals only. Its
        ``sampling_rate_hz``, when it has one, must be the recording's.
    steering_calculator : SteeringCalculator, optional
        Steering-delay calculator. Required for beamforming to run.
    ground_truth_paths : list of GroundTruthPath, optional
        Ground truth to carry alongside the data, for plotting and scoring. Not used to
        produce the snapshots.
    snapshot_duration_s : float, optional
        Length of each snapshot, in seconds. Default 1. This is the integration time, so
        it trades bearing-rate resolution against detection sensitivity.
    snapshot_interval_s : float, optional
        Time between the starts of consecutive snapshots, in seconds. Defaults to
        ``snapshot_duration_s``, for contiguous snapshots; a smaller value overlaps them.
    start_offset_s : float, optional
        Where in the recording to begin, in seconds. Default 0.
    num_snapshots : int, optional
        How many snapshots to yield. Defaults to every complete snapshot the recording
        holds after ``start_offset_s``.
    channels : sequence of int, optional
        Recording channels to play back, in array order. Defaults to all of them. The
        array must describe the same subset.
    remove_mean : bool, optional
        Whether to subtract each channel's mean over the snapshot. Default ``True``, since
        hydrophone preamplifiers carry a DC offset that would otherwise dominate the
        lowest frequency bin.

    """

    recording: SonarRecording = Property(doc="Recorded samples to play back")
    snapshot_duration_s: float = Property(default=1.0, doc="Length of each snapshot (s)")
    snapshot_interval_s: float | None = Property(
        default=None,
        doc="Time between snapshot starts (s); defaults to snapshot_duration_s",
    )
    start_offset_s: float = Property(default=0.0, doc="Offset into the recording to start at (s)")
    num_snapshots: int | None = Property(
        default=None,
        doc="Number of snapshots to yield; defaults to filling the recording",
    )
    channels: Sequence[int] | None = Property(
        default=None,
        doc="Recording channels to play back, in array order; defaults to all channels",
    )
    remove_mean: bool = Property(
        default=True,
        doc="Whether to subtract each channel's mean over the snapshot",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Check the snapshot settings against the recording, array and beamformer.

        Raises
        ------
        TypeError
            If ``recording`` is not a :class:`~bluepebble.reader.SonarRecording`, or a
            ``noise_model`` is given.
        ValueError
            If a snapshot setting is out of range, a channel is not in the recording, the
            array's sensor count differs from the channel count, or the beamformer expects
            another sampling rate or carrier.

        """
        super().__init__(*args, **kwargs)
        if not isinstance(self.recording, SonarRecording):
            raise TypeError(
                f"recording must be a SonarRecording, got {type(self.recording).__name__}."
            )
        if self.noise_model is not None:
            raise TypeError(
                f"{type(self).__name__} plays a recording back as it is and takes no "
                "noise_model; the recording already holds its noise."
            )

        if self.snapshot_duration_s <= 0:
            raise ValueError(
                f"snapshot_duration_s must be positive, got {self.snapshot_duration_s}."
            )
        if self.snapshot_interval_s is None:
            self.snapshot_interval_s = self.snapshot_duration_s
        elif self.snapshot_interval_s <= 0:
            raise ValueError(
                f"snapshot_interval_s must be positive, got {self.snapshot_interval_s}."
            )
        if self.start_offset_s < 0:
            raise ValueError(f"start_offset_s must be non-negative, got {self.start_offset_s}.")
        if self.num_snapshots is not None and self.num_snapshots < 0:
            raise ValueError(f"num_snapshots must be non-negative, got {self.num_snapshots}.")

        if self.channels is not None:
            self.channels = [int(channel) for channel in self.channels]
            out_of_range = [c for c in self.channels if not 0 <= c < self.recording.num_channels]
            if out_of_range:
                raise ValueError(
                    f"channels {out_of_range} are outside the recording's channels "
                    f"0 to {self.recording.num_channels - 1}."
                )

        if self.array is not None and self.array.num_sensors != self.num_channels:
            raise ValueError(
                f"The array has {self.array.num_sensors} sensors but {self.num_channels} "
                "channels are played back. Set channels and the array to the same subset."
            )

        sampling_rate_hz = getattr(self.beamformer, "sampling_rate_hz", None)
        if sampling_rate_hz is not None and not math.isclose(
            sampling_rate_hz, self.recording.sample_rate_hz, rel_tol=1e-9
        ):
            raise ValueError(
                f"The beamformer's sampling_rate_hz ({sampling_rate_hz} Hz) must be the "
                f"recording's ({self.recording.sample_rate_hz} Hz)."
            )
        self._check_beamformer_carrier()

    def __repr__(self) -> str:
        """Return a concise description of the playback."""
        return (
            f"{type(self).__name__}({self.num_channels} ch, "
            f"{len(self)} x {self.snapshot_duration_s:g} s snapshots "
            f"every {self.snapshot_interval_s:g} s from {self.start_offset_s:g} s)"
        )

    def __len__(self) -> int:
        """Return the number of snapshots :meth:`sensor_data_gen` yields."""
        return self.total_snapshots

    @property
    def num_channels(self) -> int:
        """Number of channels in each snapshot, after any channel selection."""
        if self.channels is None:
            return self.recording.num_channels
        return len(self.channels)

    @property
    def total_snapshots(self) -> int:
        """Number of complete snapshots to play back, at most ``num_snapshots``.

        Only whole snapshots count: a partial one at the end would integrate less data
        than the rest, and so have a different noise floor.
        """
        interval_s = self.snapshot_interval_s or self.snapshot_duration_s
        available_s = self.recording.duration_s - self.start_offset_s - self.snapshot_duration_s
        # Allow for rounding in the duration, so a recording of exactly N snapshots plays N.
        if available_s < -1e-9:
            available = 0
        else:
            available = int(np.floor(available_s / interval_s + 1e-9)) + 1
        if self.num_snapshots is None:
            return available
        return min(self.num_snapshots, available)

    def snapshot_times_s(self) -> FloatArray:
        """Return the start of each snapshot, in seconds into the recording."""
        interval_s = self.snapshot_interval_s or self.snapshot_duration_s
        return self.start_offset_s + interval_s * np.arange(self.total_snapshots)

    def snapshot_timestamps(self) -> list[datetime]:
        """Return the UTC time at the centre of each snapshot.

        A snapshot is stamped at its centre because that is the time its integrated power
        belongs to, and the time the array geometry is taken at.
        """
        centre_s = self.snapshot_duration_s / 2.0
        return [
            self.recording.start_time + timedelta(seconds=float(time_s) + centre_s)
            for time_s in self.snapshot_times_s()
        ]

    def read_snapshot(self, time_s: float) -> FloatArray:
        """Read one snapshot of the selected channels, with any mean removed.

        Parameters
        ----------
        time_s : float
            Start of the snapshot, in seconds into the recording.

        Returns
        -------
        numpy.ndarray
            Signals, shape ``(num_channels, num_samples)``.

        """
        signals = self.recording.read_seconds(time_s, self.snapshot_duration_s)
        if self.channels is not None:
            signals = signals[list(self.channels)]
        if self.remove_mean and signals.size:
            signals = signals - signals.mean(axis=1, keepdims=True)
        return signals

    def sensor_data_gen(self) -> Iterator[SensorBatch]:
        """Yield each snapshot, beamformed when a beamformer is configured.

        Yields
        ------
        tuple of (datetime, set of PassiveSonarSensorData)
            The snapshot's centre time and a one-element set holding its data.

        Raises
        ------
        ValueError
            If the array has no state at a snapshot time, e.g. a moving platform that
            has not been moved there.

        """
        for time_s, timestamp in zip(
            self.snapshot_times_s(), self.snapshot_timestamps(), strict=True
        ):
            signals = self.read_snapshot(float(time_s))
            beamformed, bearings = self._beamform_if_configured(timestamp, signals)
            sensor_data = self._make_sensor_data(timestamp, signals, beamformed, bearings)
            yield timestamp, {sensor_data}

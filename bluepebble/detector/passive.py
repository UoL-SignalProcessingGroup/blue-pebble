"""Defines a passive sonar detector that processes beamformed sensor data."""

from collections import defaultdict, deque
from collections.abc import Generator, Iterable
from datetime import datetime
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stonesoup.base import Base, Property
from stonesoup.buffered_generator import BufferedGenerator
from stonesoup.reader.base import DetectionReader
from stonesoup.types.angle import Bearing
from stonesoup.types.detection import Detection
from tqdm import tqdm

from ..sigproc.utils import parabolic_peak_offset
from ..types.sensordata import PassiveSonarSensorData
from .algorithms import _EPS, _CFARDetectorBase, _directional_power

FloatArray: TypeAlias = NDArray[np.float64]
DetectionArray: TypeAlias = NDArray[np.float64]
SensorDataStep: TypeAlias = tuple[datetime, Iterable["PassiveSonarSensorData"]]
DetectionBatch: TypeAlias = tuple[datetime, set[Detection]]
_BandedStep: TypeAlias = tuple[datetime, dict[str, set[Detection]]]


def _lazy_progress_bar(iterable: Iterable, desc: str, total: int | None) -> Iterable:
    """Wrap ``iterable`` with a progress bar that only appears once the first item arrives.

    A plain ``tqdm(iterable)`` renders its 0% frame the moment it's constructed, before the
    wrapped iterable has produced anything. That's misleading when the iterable's own first
    ``next()`` call blocks on something that reports its own progress -- e.g. a simulator's
    ``sensor_data_gen(progress_bar=True)`` building target propagation up front -- since the
    two bars would then interleave instead of appearing in sequence.
    """
    bar: tqdm | None = None
    try:
        for item in iterable:
            if bar is None:
                bar = tqdm(desc=desc, total=total)
            yield item
            bar.update(1)
    finally:
        if bar is not None:
            bar.close()


def _reject_removed_kwargs(detector_name: str, kwargs: dict[str, object]) -> None:
    """Point callers of the removed fixed ``steering_azimuths_rad`` grid at its replacement."""
    # Caught before Stone Soup's Base, whose "unexpected keyword argument" names the mistake but
    # not its replacement.
    if "steering_azimuths_rad" in kwargs:
        raise TypeError(
            f"steering_azimuths_rad was removed from {detector_name} in v0.6.0. Each scan's "
            "bearings travel on the sensor data (PassiveSonarSensorData.steering_bearings_rad), "
            "which the simulator fills in."
        )


def _scan_bearings(sensor_data: PassiveSonarSensorData) -> FloatArray:
    """Return a scan's beam bearings.

    Raises
    ------
    ValueError
        If the sensor data carries no bearings.

    """
    # getattr, so sensor data from readers that predate per-scan bearings gets the error below
    # rather than an AttributeError.
    bearings_rad = getattr(sensor_data, "steering_bearings_rad", None)
    if bearings_rad is not None:
        return np.asarray(bearings_rad, dtype=np.float64)
    raise ValueError(
        f"The sensor data at {sensor_data.timestamp} has no steering_bearings_rad, so its "
        "beams have no bearings. Simulators with a steering calculator fill them in; for "
        "other sources, set steering_bearings_rad on each PassiveSonarSensorData."
    )


_INTERPOLATE_BEARING_DOC = (
    "If True, report each detection's bearing at the fitted peak of beam power rather than at "
    "the detecting beam's centre. A parabola is fitted to the frame-integrated power, in dB, of "
    "the detecting beam and its two neighbours. The default, False, reports the beam centre."
)


def _detection_bearings(
    detector: _CFARDetectorBase,
    beamformed_data: ArrayLike,
    bearings_rad: FloatArray,
    raw_detections: DetectionArray,
    interpolate: bool,
) -> FloatArray:
    r"""Return the bearing of each detection in a scan.

    Parameters
    ----------
    detector : _CFARDetectorBase
        The detector that produced ``raw_detections``.
    beamformed_data : ArrayLike
        The scan's beamformer output, with shape ``(num_beams, num_frames)``.
    bearings_rad : FloatArray
        The scan's beam bearings in radians, with shape ``(num_beams,)``.
    raw_detections : DetectionArray
        The detector's ``[beam_index, snr_db]`` rows.
    interpolate : bool
        Whether to refine each bearing to the fitted peak of beam power.

    Returns
    -------
    FloatArray
        One bearing per detection, in radians. With ``interpolate`` False these are the
        detecting beams' centres.

    Notes
    -----
    The fit is made in beam index, where a mainlobe in dB is close to a parabola, and gives an
    offset :math:`\delta` of up to half a beam from the detecting beam :math:`k`. The bearing
    is then read off the straight line between that beam's centre and the neighbour on the
    offset's side,

    .. math::

        \theta = \theta_k + \delta \, (\theta_{k \pm 1} - \theta_k) \, \mathrm{sgn}(\delta),

    with the step wrapped to +/-180 degrees. The result therefore always lies between two
    adjacent beam centres, whatever the beam spacing.

    Assumptions
    -----------
    - One source dominates the three beams, so their powers trace a single mainlobe.
    - The beams are close enough that at least three sample the mainlobe.
    - Bearing varies linearly with beam index between neighbouring beams. This is exact for
      beams evenly spaced in bearing. For beams evenly spaced in its sine the error grows towards
      endfire, where it reaches about a fifth of a degree with a hundred beams over a half-plane.
    - A detection that is not a local maximum of beam power, or that sits on the edge beam of
      a sweep that is not circular, keeps its beam centre.

    """
    beam_indices = raw_detections[:, 0].astype(int)
    bearings = np.asarray(bearings_rad, dtype=np.float64)[beam_indices]
    num_beams = len(bearings_rad)
    if not interpolate or num_beams < 3:
        return bearings

    power_db = 10.0 * np.log10(np.maximum(detector.integrated_power(beamformed_data), _EPS))
    for row, k in enumerate(beam_indices):
        if detector.circular:
            below, above = (k - 1) % num_beams, (k + 1) % num_beams
        elif 0 < k < num_beams - 1:
            below, above = k - 1, k + 1
        else:
            continue
        mainlobe = power_db[[below, k, above]]
        if mainlobe[1] < max(mainlobe[0], mainlobe[2]):
            continue
        offset = parabolic_peak_offset(mainlobe, 1)
        step_up = _wrap_to_pi(bearings_rad[above] - bearings_rad[k])
        step_down = _wrap_to_pi(bearings_rad[k] - bearings_rad[below])
        bearings[row] += offset * (step_up if offset >= 0 else step_down)
    return bearings


def _wrap_to_pi(angle_rad: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def beam_power(beamformed_data: ArrayLike, decibels: bool = False) -> FloatArray:
    """Per-beam power, averaged over frames.

    .. rubric:: Which reduction do you want?

    Three functions turn a beamformed frame into a per-beam map. They differ only in what
    the result is measured against:

    ==============================  ======================================================
    :func:`beam_power`              nothing, absolute power
    :func:`beam_snr`                a percentile of the whole scan, so bearings compare
    :meth:`~.algorithms._CFARDetectorBase.detection_snr_map`
                                    the detector's own local training cells, which is what
                                    its threshold was compared against
    ==============================  ======================================================

    Most callers need none of them. :class:`PassiveSonarDetector` and :class:`BandDetector`
    record a map every timestep in ``reported_snr_history``, choosing between the last two with
    ``reported_snr_reference``; that is the normal way to obtain one.

    Use this rather than computing ``|data|**2`` directly. ``BeamformedData`` is deliberately
    either complex amplitude or already-real power depending on the beamformer, and squaring
    the real-power case a second time double-applies the power law; see
    :func:`~.algorithms._directional_power`. That mistake is invisible in the output and
    silently breaks any Pfa calibration downstream, so the distinction is worth keeping in one
    place.

    Parameters
    ----------
    beamformed_data : ArrayLike
        Beamformer output with shape ``(num_beams, num_frames)``.
    decibels : bool, optional
        Return ``10 * log10(power)`` rather than linear power, by default False.

    Returns
    -------
    FloatArray
        Per-beam power with shape ``(num_beams,)``, linear unless ``decibels`` is set.

    """
    power = np.mean(_directional_power(beamformed_data), axis=1)
    return 10 * np.log10(power) if decibels else power


def beam_snr(
    beamformed_data: ArrayLike,
    percentile: int = 10,
) -> FloatArray:
    """Per-beam SNR in dB against a scan-wide noise floor.

    Each beam is measured against a single percentile of the directional power across the
    whole scan, which makes the result comparable between bearings and between snapshots
    whose absolute levels differ. It is blind to noise that varies with bearing; for the
    estimate a CFAR detector actually thresholds against, see
    :meth:`~.algorithms._CFARDetectorBase.detection_snr_map`.

    :class:`PassiveSonarDetector` and :class:`BandDetector` call this to build the map they
    record when ``reported_snr_reference="global"``. Detection itself never uses it. See
    :func:`beam_power` for when to reach for this rather than the alternatives.

    Parameters
    ----------
    beamformed_data : ArrayLike
        Beamformer output with shape ``(num_beams, num_frames)``.
    percentile : int, optional
        Percentile of directional power taken as the noise floor, by default 10. Pass 50 for
        a median reference, which is the more robust choice when strong sources occupy a
        large fraction of the scan.

    Returns
    -------
    FloatArray
        Per-beam SNR in dB with shape ``(num_beams,)``.

    """
    directional_power = beam_power(beamformed_data)
    noise_power_estimate = np.percentile(directional_power, percentile)
    epsilon = np.finfo(float).eps
    return 10 * np.log10((directional_power + epsilon) / (noise_power_estimate + epsilon))


_REPORTED_SNR_REFERENCES = ("local", "global")


def _reported_snr_map(
    detector: _CFARDetectorBase,
    beamformed_data: ArrayLike,
    reported_snr_reference: str,
    snr_percentile: int,
) -> FloatArray:
    """Per-beam SNR against the requested noise reference.

    The two answer different questions. ``"local"`` is the detector's own training-cell
    estimate, the quantity its threshold was actually compared against, and the one that
    follows a noise field varying with bearing. ``"global"`` measures every beam against a
    single percentile of the whole scan, which is comparable across bearings and over time
    but blind to a noisy sector.

    ``"local"`` is contaminated by the target itself when the training cells fall inside its
    mainlobe, which compresses strong peaks; see
    :func:`~bluepebble.sigproc.cfar_window_for_mainlobe` for sizing a window that avoids it.

    Parameters
    ----------
    detector : _CFARDetectorBase
        Detector whose local noise-floor estimate is used for ``"local"``.
    beamformed_data : ArrayLike
        Raw beamformed data for one timestep, shape ``(num_beams, num_frames)``.
    reported_snr_reference : str
        ``"local"`` or ``"global"``.
    snr_percentile : int
        Percentile of directional power taken as the noise floor for ``"global"``. Ignored
        otherwise.

    Returns
    -------
    FloatArray
        Per-beam SNR in dB, shape ``(num_beams,)``.

    Raises
    ------
    ValueError
        If ``reported_snr_reference`` is not one of the supported options.

    """
    if reported_snr_reference == "local":
        return detector.detection_snr_map(beamformed_data)
    if reported_snr_reference == "global":
        return beam_snr(beamformed_data, percentile=snr_percentile)
    raise ValueError(
        f"reported_snr_reference must be one of {_REPORTED_SNR_REFERENCES}, "
        f"got {reported_snr_reference!r}"
    )


class PassiveSonarDetector(DetectionReader):
    """A passive sonar detector that processes beamformed sensor data.

    This detector takes ``PassiveSonarSensorData`` as input and runs a single CFAR-family
    ``detector`` directly against each frame's raw beamformed power map. Frame integration,
    local noise-floor estimation, and wrap-aware peak consolidation are all handled internally
    by the detector (see :mod:`.algorithms`). Each detection's state vector holds one element,
    the detecting beam's bearing for that scan (read from the sensor data's
    ``steering_bearings_rad``) as a Stone Soup
    :class:`~stonesoup.types.angle.Bearing`, so a tracker's innovations wrap correctly at
    +/-180 degrees instead of reading a small step across the wrap as a jump of nearly 360.

    A beam centre is only as fine as the beam spacing, and a slowly moving source keeps the same
    one for many scans, so its bearing error repeats and then jumps. Set
    ``interpolate_bearing`` to report the fitted peak of beam power across the detecting beam
    and its two neighbours instead.

    In sonar terms this is noise normalisation across bearing followed by a detection threshold
    on the normalised beam powers; CA-CFAR corresponds to a split-window normaliser. See
    "Relation to sonar noise normalisation" in :class:`~.algorithms._CFARDetectorBase` and
    Stergiopoulos (1995) and Abraham (2019), cited there.

    Attributes
    ----------
    detector : _CFARDetectorBase
        The CFAR detector (e.g. :class:`~.algorithms.OSCFARDetector`) applied to each frame's
        raw beamformed data.
    sensor_data_gen : Generator[SensorDataStep, None, None]
        Generator yielding sensor-data batches.
    interpolate_bearing : bool
        Whether each detection's bearing is the fitted peak of beam power (True) or the
        detecting beam's centre (False, the default).

    """

    detector: _CFARDetectorBase = Property(
        doc="CFAR detector applied to each frame's raw beamformed data.",
    )
    sensor_data_gen: Generator[SensorDataStep, None, None] = Property(
        doc="Generator that yields PassiveSonarSensorData objects",
    )
    reported_snr_reference: str = Property(
        default="global",
        doc="Noise reference for the reported SNR map: 'global' (a single percentile across "
        "the whole scan, comparable between bearings, and the pre-refactor behaviour) or "
        "'local' (the detector's own training-cell estimate, the quantity its threshold was "
        "actually compared against, which flattens a strong target's apparent SNR because the "
        "training cells sit in its skirts). Detection always uses the local estimate "
        "internally; this only sets what is reported.",
    )
    snr_percentile: int = Property(
        default=10,
        doc="Percentile of directional power used as the noise floor when "
        "reported_snr_reference is 'global'. Ignored otherwise.",
    )
    interpolate_bearing: bool = Property(default=False, doc=_INTERPOLATE_BEARING_DOC)

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the passive sonar detector."""
        _reject_removed_kwargs(type(self).__name__, kwargs)
        super().__init__(*args, **kwargs)
        self._reported_snr_history: list[FloatArray] = []
        self._steering_bearings_history: list[FloatArray] = []

    @property
    def reported_snr_history(self) -> FloatArray:
        """Recorded SNR history.

        Returns
        -------
        FloatArray
            Array of shape (num_timesteps, num_beams) containing SNR values. If no history is
            available an empty array is returned.

        """
        if not self._reported_snr_history:
            return np.array([], dtype=np.float64)
        return np.asarray(self._reported_snr_history, dtype=np.float64)

    @property
    def steering_bearings_history(self) -> FloatArray:
        """Each processed scan's beam bearings, row for row with :attr:`reported_snr_history`.

        Returns
        -------
        FloatArray
            Array of shape (num_timesteps, num_beams), in radians anticlockwise from +x. An
            array-frame grid turns with the array, so rows differ through a turn; pass this
            (in degrees) to :func:`~bluepebble.plotter.plot_btr` as ``steering_azimuths``. If
            no history is available an empty array is returned.

        """
        if not self._steering_bearings_history:
            return np.array([], dtype=np.float64)
        return np.asarray(self._steering_bearings_history, dtype=np.float64)

    @BufferedGenerator.generator_method
    def detections_gen(
        self,
        progress_bar: bool = False,
        total_timesteps: int | None = None,
    ) -> Generator[DetectionBatch, None, None]:
        """Generate detections from sensor data.

        Iterates through ``sensor_data_gen`` and runs ``detector`` directly against each
        frame's raw beamformed data, yielding Stone Soup ``Detection`` objects (bearing-only
        measurements, each a :class:`~stonesoup.types.angle.Bearing`).

        Parameters
        ----------
        progress_bar : bool, optional
            If True, wrap the input generator with a progress bar (default is False).
        total_timesteps : int, optional
            Total number of timesteps for the progress bar. Required if `progress_bar` is True.

        Yields
        ------
        tuple
            A tuple of ``(timestamp, set[Detection])`` for each processed timestep.

        """
        sensor_data_iterator: Iterable[SensorDataStep] = self.sensor_data_gen
        if progress_bar:
            sensor_data_iterator = _lazy_progress_bar(
                sensor_data_iterator, "Generating Detections", total_timesteps
            )

        for timestamp, sensor_data_set in sensor_data_iterator:
            detections: set[Detection] = set()
            snr: FloatArray = np.array([], dtype=np.float64)
            bearings_rad: FloatArray = np.array([], dtype=np.float64)

            for sensor_data in sensor_data_set:
                beamformed_data = sensor_data.beamformed_data

                if beamformed_data is None or beamformed_data.size == 0:
                    continue

                bearings_rad = _scan_bearings(sensor_data)
                # detection_snr_map() and detect() each estimate the noise floor independently, a
                # modest redundant computation in exchange for keeping "report the full
                # picture" and "decide detections" as separate concerns. Worth revisiting if
                # this shows up in profiling.
                snr = _reported_snr_map(
                    self.detector,
                    beamformed_data,
                    self.reported_snr_reference,
                    self.snr_percentile,
                )
                raw_detections: DetectionArray = self.detector.detect(beamformed_data)

                if raw_detections.size > 0:
                    detection_bearings_rad = _detection_bearings(
                        self.detector,
                        beamformed_data,
                        bearings_rad,
                        raw_detections,
                        self.interpolate_bearing,
                    )
                    for raw_det, bearing_rad in zip(
                        raw_detections, detection_bearings_rad, strict=True
                    ):
                        detections.add(
                            Detection(
                                state_vector=[[Bearing(bearing_rad)]],
                                timestamp=sensor_data.timestamp,
                                metadata={"snr_db": raw_det[1]},
                            )
                        )

            self._reported_snr_history.append(snr)
            self._steering_bearings_history.append(bearings_rad)

            yield timestamp, detections


class BandDetector(Base):
    """CFAR detector for one frequency band.

    Each band of a multiband beamformer gets its own instance, so bands can differ in
    sensitivity (guard/training cell sizing, target Pfa, etc). Bands are matched to detectors
    by label; see :class:`MultibandPassiveSonarDetector`.

    Noise statistics differ between bands, so a ``noise_calibration`` is per band: calibrate
    each band's detector with :class:`~.calibration.NoiseCalibrator` on that band's slices of
    noise-only multiband output, selected with
    ``beamformed_scans_from_sensor_data(sensor_data_gen, band_label=...)``. Each band's detector
    picks its threshold mode independently, and a band in fixed mode (``threshold_factor``) needs
    no calibration.
    """

    detector: _CFARDetectorBase = Property(
        doc="CFAR detector applied to this band's raw beamformed data.",
    )
    reported_snr_reference: str = Property(
        default="global",
        doc="Noise reference for the reported SNR map: 'global' (a single percentile across "
        "the whole scan, comparable between bearings, and the pre-refactor behaviour) or "
        "'local' (the detector's own training-cell estimate, the quantity its threshold was "
        "actually compared against, which flattens a strong target's apparent SNR because the "
        "training cells sit in its skirts). Detection always uses the local estimate "
        "internally; this only sets what is reported.",
    )
    snr_percentile: int = Property(
        default=10,
        doc="Percentile of directional power used as the noise floor when "
        "reported_snr_reference is 'global'. Ignored otherwise.",
    )
    interpolate_bearing: bool = Property(default=False, doc=_INTERPOLATE_BEARING_DOC)

    def detect(self, beamformed_data: ArrayLike) -> tuple[FloatArray, DetectionArray]:
        """Run this band's detector against its raw beamformed data.

        Parameters
        ----------
        beamformed_data : ArrayLike
            This band's beamformer output, with shape ``(num_beams, num_frames)``.

        Returns
        -------
        tuple[FloatArray, DetectionArray]
            The band's full per-beam SNR map, and the detections found in it.

        """
        snr = _reported_snr_map(
            self.detector, beamformed_data, self.reported_snr_reference, self.snr_percentile
        )
        detections = self.detector.detect(beamformed_data)
        return snr, detections


class _SensorDataPump:
    """Step a source generator once and fan each result out to every subscriber.

    A sensor-data generator can only be consumed once, but a multiband detector and its
    per-band readers all need the same stream. Each subscriber gets its own queue; whichever
    one runs dry first advances the shared source and appends the result to every queue.
    That keeps K band readers on one simulation pass.
    """

    def __init__(self, source: "Generator[_BandedStep, None, None]") -> None:
        """Wrap a source generator that yields per-band detection batches."""
        self._source = source
        self._queues: list[deque[_BandedStep]] = []
        self._started = False

    def subscribe(self) -> int:
        """Register a new subscriber and return its identifier.

        Returns
        -------
        int
            Queue index for the new subscriber.

        Raises
        ------
        RuntimeError
            If the source has already been advanced, since the new subscriber would
            silently miss everything consumed so far.

        """
        if self._started:
            raise RuntimeError(
                "Cannot subscribe after iteration has started: this reader would miss "
                "every timestep already consumed. Create all band readers before "
                "iterating any of them."
            )
        self._queues.append(deque())
        return len(self._queues) - 1

    def stream(self, subscriber_id: int) -> "Generator[_BandedStep, None, None]":
        """Yield every step for one subscriber, advancing the source only when needed.

        Parameters
        ----------
        subscriber_id : int
            Identifier returned by :meth:`subscribe`.

        Yields
        ------
        _BandedStep
            The next timestep for this subscriber.

        """
        queue = self._queues[subscriber_id]
        while True:
            while not queue:
                self._started = True
                try:
                    item = next(self._source)
                except StopIteration:
                    return
                for each in self._queues:
                    each.append(item)
            yield queue.popleft()


class MultibandPassiveSonarDetector(DetectionReader):
    """Detect independently in each band of a multiband beamformer's output.

    This detector consumes the three-dimensional ``beamformed_data`` produced by a
    beamformer configured with :class:`~.FrequencyBand` objects, and applies a separate
    :class:`BandDetector` to each band's power map. Bands are matched to detectors by the
    labels carried on the sensor data, so a band's ``label`` must appear in
    ``band_detectors`` unless a ``default_detector`` is set.

    Separate or combined tracking
    -----------------------------
    Iterating this detector yields the **union** of all bands' detections per timestep, so it
    is a drop-in :class:`~stonesoup.reader.base.DetectionReader` for a single tracker. Every
    detection carries its originating band in ``metadata['band']``, so provenance survives
    into a track's associated detections.

    For per-band tracking, :meth:`band_reader` returns a reader restricted to one band,
    suitable for feeding one tracker per band. All readers share a single pass over the
    sensor data, so K trackers cost one simulation. Create every band reader before
    iterating any of them.

    Each reader may be iterated once, as the underlying sensor-data generator is consumed.
    Detections hold their bearing for that scan as a :class:`~stonesoup.types.angle.Bearing`,
    as in :class:`PassiveSonarDetector`.
    """

    band_detectors: dict[str, BandDetector] = Property(
        doc="Detector per band, keyed by the band's label.",
    )
    sensor_data_gen: Generator[SensorDataStep, None, None] = Property(
        doc="Generator that yields PassiveSonarSensorData objects",
    )
    default_detector: BandDetector | None = Property(
        default=None,
        doc="Detector for bands with no entry in 'band_detectors'. When None, an "
        "unrecognised band label is an error.",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the multiband detector."""
        _reject_removed_kwargs(type(self).__name__, kwargs)
        super().__init__(*args, **kwargs)
        self._reported_snr_history: dict[str, list[FloatArray]] = defaultdict(list)
        self._steering_bearings_history: list[FloatArray] = []
        self._pump = _SensorDataPump(self._banded_steps())
        self._subscriber_id: int | None = None

    @property
    def reported_snr_history(self) -> dict[str, FloatArray]:
        """Recorded SNR history per band.

        Returns
        -------
        dict of str to FloatArray
            Maps each band label to an array of shape ``(num_timesteps, num_beams)``.
            Bands are present only once they have been processed, so this is empty before
            iteration begins.

        """
        return {
            label: np.asarray(rows, dtype=np.float64)
            for label, rows in self._reported_snr_history.items()
        }

    @property
    def steering_bearings_history(self) -> FloatArray:
        """Each processed scan's beam bearings, shared by every band.

        Returns
        -------
        FloatArray
            Array of shape (num_timesteps, num_beams), in radians anticlockwise from +x, row
            for row with each band's :attr:`reported_snr_history`. Empty before iteration
            begins.

        """
        if not self._steering_bearings_history:
            return np.array([], dtype=np.float64)
        return np.asarray(self._steering_bearings_history, dtype=np.float64)

    def band_reader(self, band_label: str) -> "_BandDetectionReader":
        """Return a detection reader restricted to a single band.

        Parameters
        ----------
        band_label : str
            Label of the band to read, matching a :class:`~.FrequencyBand` label.

        Returns
        -------
        _BandDetectionReader
            A reader yielding only this band's detections, sharing the parent's single pass
            over the sensor data.

        Raises
        ------
        RuntimeError
            If iteration has already started (see :meth:`_SensorDataPump.subscribe`).

        """
        return _BandDetectionReader(
            parent=self,
            band_label=band_label,
            subscriber_id=self._pump.subscribe(),
        )

    def _detector_for(self, band_label: str) -> BandDetector:
        """Return the detector configured for a band.

        Parameters
        ----------
        band_label : str
            Band label taken from the sensor data.

        Returns
        -------
        BandDetector
            The band's own detector, or ``default_detector`` when it has no entry.

        Raises
        ------
        KeyError
            If the band has no detector and no ``default_detector`` is configured.

        """
        detector = self.band_detectors.get(band_label, self.default_detector)
        if detector is None:
            raise KeyError(
                f"No detector for band {band_label!r} and no default_detector is set. "
                f"Configured bands: {sorted(self.band_detectors)}"
            )
        return detector

    def _banded_steps(self) -> "Generator[_BandedStep, None, None]":
        """Process each sensor-data step into per-band detection sets.

        This runs exactly once per timestep no matter how many readers are attached, and is
        where SNR history is recorded.

        Yields
        ------
        tuple of (datetime, dict)
            Timestamp and a mapping of band label to that band's detections.

        Raises
        ------
        ValueError
            If the beamformed data is not three-dimensional with band labels, which means
            the beamformer was not configured with bands.

        """
        for timestamp, sensor_data_set in self.sensor_data_gen:
            detections_by_band: dict[str, set[Detection]] = defaultdict(set)

            for sensor_data in sensor_data_set:
                beamformed_data = sensor_data.beamformed_data
                if beamformed_data is None or beamformed_data.size == 0:
                    continue

                data = np.asarray(beamformed_data)
                band_labels = sensor_data.band_labels
                if band_labels is None or data.ndim != 3:
                    raise ValueError(
                        "MultibandPassiveSonarDetector requires beamformed data with a "
                        f"band axis, but got {data.ndim}D data with band_labels="
                        f"{band_labels!r}. Configure the beamformer with 'bands', or use "
                        "PassiveSonarDetector for single-band output."
                    )

                bearings_rad = _scan_bearings(sensor_data)
                self._steering_bearings_history.append(bearings_rad)
                for band_idx, band_label in enumerate(band_labels):
                    band_detector = self._detector_for(band_label)
                    snr, raw_detections = band_detector.detect(data[band_idx])
                    self._reported_snr_history[band_label].append(snr)
                    if raw_detections.size == 0:
                        continue

                    detection_bearings_rad = _detection_bearings(
                        band_detector.detector,
                        data[band_idx],
                        bearings_rad,
                        raw_detections,
                        band_detector.interpolate_bearing,
                    )
                    for raw_det, bearing_rad in zip(
                        raw_detections, detection_bearings_rad, strict=True
                    ):
                        detections_by_band[band_label].add(
                            Detection(
                                state_vector=[[Bearing(bearing_rad)]],
                                timestamp=sensor_data.timestamp,
                                metadata={"band": band_label, "snr_db": float(raw_det[1])},
                            )
                        )

            yield timestamp, dict(detections_by_band)

    @BufferedGenerator.generator_method
    def detections_gen(
        self,
        progress_bar: bool = False,
        total_timesteps: int | None = None,
    ) -> Generator[DetectionBatch, None, None]:
        """Generate the union of every band's detections for each timestep.

        Parameters
        ----------
        progress_bar : bool, optional
            If True, wrap iteration with a progress bar (default is False).
        total_timesteps : int, optional
            Total number of timesteps for the progress bar.

        Yields
        ------
        tuple
            A tuple of ``(timestamp, set[Detection])`` combining all bands, where each
            detection records its band in ``metadata['band']``.

        """
        if self._subscriber_id is None:
            self._subscriber_id = self._pump.subscribe()

        steps: Iterable[_BandedStep] = self._pump.stream(self._subscriber_id)
        if progress_bar:
            steps = _lazy_progress_bar(steps, "Generating Detections", total_timesteps)

        for timestamp, detections_by_band in steps:
            combined: set[Detection] = set()
            for band_detections in detections_by_band.values():
                combined |= band_detections
            yield timestamp, combined


class _BandDetectionReader(DetectionReader):
    """Detections for one band of a parent :class:`MultibandPassiveSonarDetector`."""

    parent: MultibandPassiveSonarDetector = Property(doc="Detector producing the bands.")
    band_label: str = Property(doc="Label of the band this reader is restricted to.")
    subscriber_id: int = Property(doc="Identifier of this reader's queue on the parent pump.")

    @BufferedGenerator.generator_method
    def detections_gen(self) -> Generator[DetectionBatch, None, None]:
        """Generate this band's detections for each timestep.

        Yields
        ------
        tuple
            A tuple of ``(timestamp, set[Detection])`` for this band alone. The set is
            empty for timesteps where the band produced no detections.

        """
        for timestamp, detections_by_band in self.parent._pump.stream(self.subscriber_id):
            yield timestamp, detections_by_band.get(self.band_label, set())

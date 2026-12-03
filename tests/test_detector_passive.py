"""Tests for passive detector behaviour."""

from __future__ import annotations

import sys
from datetime import datetime
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from .support import (
    install_fake_stonesoup,
    install_repo_package,
    load_package_module_from_repo,
)


def _install_fake_passive_dependencies(monkeypatch) -> None:
    """Install minimal Stone Soup and detector dependencies for passive detector imports."""
    install_fake_stonesoup(monkeypatch)

    stonesoup_module = sys.modules["stonesoup"]
    stonesoup_base_module = sys.modules["stonesoup.base"]

    buffered_generator_module = ModuleType("stonesoup.buffered_generator")

    class FakeBufferedGenerator:
        """Minimal decorator container for generator methods."""

        @staticmethod
        def generator_method(func):
            """Return the wrapped generator unchanged for tests."""
            return func

    buffered_generator_module.BufferedGenerator = FakeBufferedGenerator

    reader_module = ModuleType("stonesoup.reader")
    reader_base_module = ModuleType("stonesoup.reader.base")
    reader_base_module.DetectionReader = type(
        "DetectionReader",
        (stonesoup_base_module.Base,),
        {},
    )
    reader_module.base = reader_base_module

    types_module = ModuleType("stonesoup.types")
    detection_module = ModuleType("stonesoup.types.detection")

    class FakeDetection:
        """Simple hashable detection object for set insertion assertions."""

        def __init__(self, state_vector, timestamp, metadata):
            # object dtype, as Stone Soup's StateVector keeps Bearing elements as Bearings.
            self.state_vector = np.asarray(state_vector, dtype=object)
            self.timestamp = timestamp
            self.metadata = metadata

    detection_module.Detection = FakeDetection
    types_module.detection = detection_module

    angle_module = ModuleType("stonesoup.types.angle")

    class FakeBearing:
        """Angle wrapped to [-pi, pi), standing in for Stone Soup's Bearing."""

        def __init__(self, value):
            self.value = (float(value) + np.pi) % (2 * np.pi) - np.pi

        def __float__(self):
            return self.value

    angle_module.Bearing = FakeBearing
    types_module.angle = angle_module

    sensordata_module = ModuleType("stonesoup.types.sensordata")
    sensordata_module.SensorData = type("SensorData", (), {})
    types_module.sensordata = sensordata_module

    stonesoup_module.buffered_generator = buffered_generator_module
    stonesoup_module.reader = reader_module
    stonesoup_module.types = types_module

    monkeypatch.setitem(
        sys.modules,
        "stonesoup.buffered_generator",
        buffered_generator_module,
    )
    monkeypatch.setitem(sys.modules, "stonesoup.reader", reader_module)
    monkeypatch.setitem(sys.modules, "stonesoup.reader.base", reader_base_module)
    monkeypatch.setitem(sys.modules, "stonesoup.types", types_module)
    monkeypatch.setitem(sys.modules, "stonesoup.types.detection", detection_module)
    monkeypatch.setitem(sys.modules, "stonesoup.types.angle", angle_module)
    monkeypatch.setitem(sys.modules, "stonesoup.types.sensordata", sensordata_module)

    # Stub bluepebble.types.sensordata so that loading passive.py does not import
    # the real module against the fake Stone Soup environment.  Left in sys.modules
    # via monkeypatch so it is cleaned up after the test and does not corrupt the
    # PassiveSonarSensorData class used by other test modules.
    bp_types_module = ModuleType("bluepebble.types")
    bp_sensordata_module = ModuleType("bluepebble.types.sensordata")
    bp_sensordata_module.PassiveSonarSensorData = type("PassiveSonarSensorData", (), {})
    bp_types_module.sensordata = bp_sensordata_module
    monkeypatch.setitem(sys.modules, "bluepebble.types", bp_types_module)
    monkeypatch.setitem(sys.modules, "bluepebble.types.sensordata", bp_sensordata_module)


def _load_passive_detector_module(monkeypatch):
    """Load ``detector/passive.py`` with lightweight dependency scaffolding.

    ``algorithms.py`` is loaded for real rather than stubbed, since ``passive.py``
    imports ``_CFARDetectorBase`` from it as a type annotation.
    """
    _install_fake_passive_dependencies(monkeypatch)
    install_repo_package(monkeypatch, "bluepebble", "bluepebble")
    install_repo_package(monkeypatch, "bluepebble.detector", "bluepebble/detector")
    # passive.py takes its peak fit from sigproc.utils, which depends only on numpy. Loading
    # that one module keeps the rest of the sigproc package out of the fake environment.
    install_repo_package(monkeypatch, "bluepebble.sigproc", "bluepebble/sigproc")
    # Registered through monkeypatch first, so the entry the loader writes is undone afterwards
    # and any real module that was there is put back.
    monkeypatch.setitem(
        sys.modules, "bluepebble.sigproc.utils", ModuleType("bluepebble.sigproc.utils")
    )
    load_package_module_from_repo(
        "bluepebble/sigproc/utils.py",
        "bluepebble.sigproc.utils",
    )
    load_package_module_from_repo(
        "bluepebble/detector/algorithms.py",
        "bluepebble.detector.algorithms",
    )
    return load_package_module_from_repo(
        "bluepebble/detector/passive.py",
        "bluepebble.detector.passive",
    )


class _FakeDetector:
    """Minimal stand-in for a ``_CFARDetectorBase``: independent detect()/detection_snr_map()."""

    def __init__(self, detect_fn, snr_fn=None):
        self._detect_fn = detect_fn
        self._snr_fn = snr_fn or (lambda data: np.zeros(np.asarray(data).shape[0]))

    def detect(self, beamformed_data):
        return self._detect_fn(np.asarray(beamformed_data))

    def detection_snr_map(self, beamformed_data):
        return self._snr_fn(np.asarray(beamformed_data))


# --------------------------------------------------------------------------
# beam_snr (standalone utility)
# --------------------------------------------------------------------------


def test_beam_power_returns_the_frame_averaged_linear_power(monkeypatch) -> None:
    """beam_power is the unnormalised power map, not an SNR."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[1.0 + 0.0j], [3.0 + 0.0j]])

    np.testing.assert_allclose(passive.beam_power(data), [1.0, 9.0])


def test_beam_power_in_decibels(monkeypatch) -> None:
    """decibels=True is 10*log10 of the same quantity."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[2.0 + 0.0j, 2.0 + 0.0j]])

    np.testing.assert_allclose(
        passive.beam_power(data, decibels=True), [10 * np.log10(4.0)], rtol=1e-6
    )


def test_beam_power_does_not_square_real_power_input(monkeypatch) -> None:
    """The reason this helper exists: BeamformedData may already be power.

    Squaring a real-power beamformer's output a second time double-applies the power law,
    which is silent in the output and breaks any Pfa calibration downstream. Amplitude and the
    power it corresponds to must give the same answer.
    """
    passive = _load_passive_detector_module(monkeypatch)
    amplitude = np.array([[1.0 + 0.0j], [3.0 + 0.0j]])
    real_power = np.abs(amplitude) ** 2

    np.testing.assert_allclose(
        passive.beam_power(amplitude), passive.beam_power(real_power)
    )


def test_snr_is_zero_db_when_every_beam_carries_equal_power(monkeypatch) -> None:
    """With a flat scan the noise floor equals every beam, whatever the percentile."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[2.0 + 0.0j], [2.0 + 0.0j], [2.0 + 0.0j]])

    np.testing.assert_allclose(
        passive.beam_snr(data, percentile=50), np.zeros(3), atol=1e-6
    )


def test_percentile_50_is_the_median_reference(monkeypatch) -> None:
    """The former 'median_power' mode is exactly percentile=50, so it needs no own option."""
    passive = _load_passive_detector_module(monkeypatch)
    rng = np.random.default_rng(0)
    data = rng.exponential(1.0, size=(9, 3))

    from_percentile = passive.beam_snr(data, percentile=50)
    power = passive.beam_power(data)
    eps = np.finfo(float).eps
    by_hand = 10 * np.log10((power + eps) / (np.median(power) + eps))

    np.testing.assert_allclose(from_percentile, by_hand)


def test_a_higher_percentile_lowers_the_reported_snr(monkeypatch) -> None:
    """A higher percentile is a higher assumed noise floor."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[1.0 + 0.0j], [np.sqrt(2) + 0.0j], [np.sqrt(3) + 0.0j], [2.0 + 0.0j]])

    low = passive.beam_snr(data, percentile=10)
    high = passive.beam_snr(data, percentile=50)

    assert high.max() < low.max()


# --------------------------------------------------------------------------
# PassiveSonarDetector
# --------------------------------------------------------------------------


def test_detections_gen_emits_bearing_detections_with_snr_metadata(monkeypatch) -> None:
    """A detection at beam index 1 should take that scan's bearing for beam 1 and its SNR."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(
        beamformed_data=np.array([[1.0 + 0.0j, 1.0 + 0.0j], [2.0 + 0.0j, 2.0 + 0.0j]]),
        timestamp=timestamp,
        steering_bearings_rad=np.array([0.1, 0.5]),
    )
    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.array([[1.0, 4.0]])),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
    )

    generated = list(detector.detections_gen())

    assert len(generated) == 1
    yielded_timestamp, detections = generated[0]
    assert yielded_timestamp == timestamp
    assert len(detections) == 1

    detection = next(iter(detections))
    assert detection.timestamp == timestamp
    assert float(detection.state_vector[0, 0]) == pytest.approx(0.5)
    # A Bearing, so trackers wrap innovations at +-180 degrees.
    assert type(detection.state_vector[0, 0]).__name__ == "FakeBearing"
    assert detection.metadata["snr_db"] == pytest.approx(4.0)


def test_detections_gen_skips_none_beamformed_data(monkeypatch) -> None:
    """Sensor data with beamformed_data=None should be silently skipped."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(beamformed_data=None, timestamp=timestamp)

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
    )

    result = list(detector.detections_gen())

    assert len(result) == 1
    _, detections = result[0]
    assert len(detections) == 0


def test_detections_gen_skips_empty_beamformed_data(monkeypatch) -> None:
    """Sensor data with a zero-size beamformed array should be silently skipped."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(
        beamformed_data=np.empty((0, 0), dtype=complex), timestamp=timestamp
    )

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
    )

    result = list(detector.detections_gen())

    assert len(result) == 1
    _, detections = result[0]
    assert len(detections) == 0


def test_detections_gen_no_detections_when_detector_finds_nothing(monkeypatch) -> None:
    """A detector reporting no detections should yield an empty set, not raise."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(
        beamformed_data=np.array([[1.0 + 0.0j, 2.0 + 0.0j]]),
        timestamp=timestamp,
        steering_bearings_rad=np.array([0.1]),
    )

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2), dtype=np.float64)),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
    )

    result = list(detector.detections_gen())

    assert len(result) == 1
    _, detections = result[0]
    assert len(detections) == 0


def test_snr_history_empty_before_any_detections(monkeypatch) -> None:
    """reported_snr_history should return an empty array on a freshly constructed detector."""
    passive = _load_passive_detector_module(monkeypatch)

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=iter(()),
    )

    history = detector.reported_snr_history
    assert history.shape == (0,)
    assert history.dtype == np.float64


def test_detections_gen_accumulates_across_multiple_sensor_data_per_step(monkeypatch) -> None:
    """Multiple sensor_data objects in one timestep should each contribute detections."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)

    bearings = np.array([0.7])
    sd1 = SimpleNamespace(
        beamformed_data=np.array([[3.0 + 0.0j]]),
        timestamp=timestamp,
        steering_bearings_rad=bearings,
    )
    sd2 = SimpleNamespace(
        beamformed_data=np.array([[5.0 + 0.0j]]),
        timestamp=timestamp,
        steering_bearings_rad=bearings,
    )

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.array([[0.0, data[0, 0].real]])),
        sensor_data_gen=iter([(timestamp, [sd1, sd2])]),
    )

    result = list(detector.detections_gen())

    assert len(result) == 1
    _, detections = result[0]
    # Both sensor_data objects trigger a detection at the same bearing, with different SNRs.
    assert len(detections) == 2
    assert {d.metadata["snr_db"] for d in detections} == {3.0, 5.0}


def test_detections_gen_empty_sensor_data_set_yields_empty_detections(monkeypatch) -> None:
    """A timestep with an empty sensor_data iterable should yield an empty detection set."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=iter([(timestamp, [])]),
    )

    result = list(detector.detections_gen())

    assert len(result) == 1
    _, detections = result[0]
    assert len(detections) == 0


def test_snr_history_accumulates_one_row_per_timestep_from_snr_map(monkeypatch) -> None:
    """reported_snr_history should record detection_snr_map()'s output, one row per timestep.

    reported_snr_reference="local" is set explicitly: this test is about the detection_snr_map()
    plumbing, and
    the default reports a scan-wide percentile that never consults it.
    """
    passive = _load_passive_detector_module(monkeypatch)
    t1 = datetime(2026, 1, 1, 12, 0, 0)
    t2 = datetime(2026, 1, 1, 12, 0, 1)

    def make_sd(t):
        return SimpleNamespace(
            beamformed_data=np.array([[1.0 + 0.0j, 1.0 + 0.0j]]),
            timestamp=t,
            steering_bearings_rad=np.array([0.1]),
        )

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(
            detect_fn=lambda data: np.empty((0, 2)),
            snr_fn=lambda data: np.array([7.0]),
        ),
        sensor_data_gen=iter([(t1, [make_sd(t1)]), (t2, [make_sd(t2)])]),
        reported_snr_reference="local",
    )

    list(detector.detections_gen())

    assert detector.reported_snr_history.shape == (2, 1)
    np.testing.assert_allclose(detector.reported_snr_history, [[7.0], [7.0]])


def test_detect_and_snr_map_are_independent_calls(monkeypatch) -> None:
    """detect() and detection_snr_map() are called separately, so their outputs need not agree.

    reported_snr_reference="local" is set explicitly so detection_snr_map() is the reported source;
    the default
    global reference would bypass it and defeat the point of the test.
    """
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(
        beamformed_data=np.array([[1.0 + 0.0j]]),
        timestamp=timestamp,
        steering_bearings_rad=np.array([0.1]),
    )

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(
            detect_fn=lambda data: np.array([[0.0, 4.0]]),
            snr_fn=lambda data: np.array([99.0]),
        ),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
        reported_snr_reference="local",
    )

    generated = list(detector.detections_gen())

    detection = next(iter(generated[0][1]))
    assert detection.metadata["snr_db"] == pytest.approx(4.0)
    np.testing.assert_allclose(detector.reported_snr_history, [[99.0]])


def test_detections_gen_progress_bar_wraps_iterator(monkeypatch) -> None:
    """When progress_bar=True, one progress bar should be created for the whole run."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(beamformed_data=None, timestamp=timestamp)

    created = []

    class FakeBar:
        def __init__(self, **kwargs):
            created.append(kwargs)

        def update(self, n):
            pass

        def close(self):
            pass

    monkeypatch.setattr(passive, "tqdm", FakeBar)

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=iter([(timestamp, [sensor_data])]),
    )

    list(detector.detections_gen(progress_bar=True, total_timesteps=5))

    assert len(created) == 1
    assert created[0]["total"] == 5
    assert created[0]["desc"] == "Generating Detections"


def test_detections_gen_progress_bar_is_created_lazily(monkeypatch) -> None:
    """The bar must not appear until sensor_data_gen yields its first item.

    A plain ``tqdm(iterable)`` renders immediately on construction, which would print
    "Generating Detections" before a slow upstream generator (e.g. one still building
    target propagation) has produced anything -- interleaving with that generator's own
    progress bar instead of appearing after it.
    """
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(beamformed_data=None, timestamp=timestamp)

    events: list[tuple[str, object]] = []

    class FakeBar:
        def __init__(self, **kwargs):
            events.append(("created", kwargs))

        def update(self, n):
            events.append(("update", n))

        def close(self):
            events.append(("close", None))

    monkeypatch.setattr(passive, "tqdm", FakeBar)

    def slow_sensor_data_gen():
        events.append(("about_to_yield", None))
        yield timestamp, [sensor_data]

    detector = passive.PassiveSonarDetector(
        detector=_FakeDetector(detect_fn=lambda data: np.empty((0, 2))),
        sensor_data_gen=slow_sensor_data_gen(),
    )

    list(detector.detections_gen(progress_bar=True, total_timesteps=1))

    assert events[0] == ("about_to_yield", None)
    assert events[1][0] == "created"
    assert events[-1] == ("close", None)


def test_snr_gives_identical_results_for_real_power_and_complex_amplitude(
    monkeypatch,
) -> None:
    """Real power input must not be squared again relative to the equivalent amplitude.

    Regression test for the same _directional_power bug covered in test_detector_algorithms.py:
    BeamformedData is deliberately either complex amplitude or already-real power (see
    bluepebble.types.sensordata.BeamformedData), and this function must treat both consistently.
    """
    passive = _load_passive_detector_module(monkeypatch)
    amplitude = np.array([[1.0 + 0.0j], [3.0 + 0.0j]])
    real_power = np.abs(amplitude) ** 2

    np.testing.assert_allclose(
        passive.beam_snr(amplitude),
        passive.beam_snr(real_power),
    )


def test_band_detector_reports_the_global_noise_floor_by_default(monkeypatch) -> None:
    """The default is the scan-wide percentile, matching pre-refactor behaviour.

    The detector's own detection_snr_map() must not be consulted in this mode, which the impossible
    sentinel below checks: if it leaked into the result the assertion would see -99.
    """
    passive = _load_passive_detector_module(monkeypatch)
    impossible = np.full(6, -99.0)
    band = passive.BandDetector(
        detector=_FakeDetector(lambda d: np.empty((0, 2)), snr_fn=lambda d: impossible)
    )

    snr, _ = band.detect(np.ones((6, 2)))

    assert band.reported_snr_reference == "global"
    assert not np.array_equal(snr, impossible)
    np.testing.assert_allclose(snr, passive.beam_snr(np.ones((6, 2))))


def test_band_detector_can_report_the_local_noise_floor(monkeypatch) -> None:
    """'local' asks for the detector's own training-cell estimate instead.

    That is the quantity its threshold was actually compared against, so it is the honest
    answer to "what did this detector see", at the cost of not being comparable between
    bearings -- a strong target flattens its own apparent SNR by sitting in its training cells.
    """
    passive = _load_passive_detector_module(monkeypatch)
    marker = np.full(6, -99.0)
    band = passive.BandDetector(
        detector=_FakeDetector(lambda d: np.empty((0, 2)), snr_fn=lambda d: marker),
        reported_snr_reference="local",
    )

    snr, _ = band.detect(np.ones((6, 2)))

    np.testing.assert_array_equal(snr, marker)


def test_band_detector_can_report_against_a_global_noise_floor(monkeypatch) -> None:
    """'global' restores the pre-refactor scan-wide percentile reference.

    The two references answer different questions -- local follows a noise field that varies
    with bearing, global is comparable between bearings -- so both are legitimate and the
    caller picks. The detector's own detection_snr_map() is not consulted in this mode, which the
    sentinel below checks by making it return something impossible.
    """
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[1.0 + 0.0j], [1.0 + 0.0j], [10.0 + 0.0j], [1.0 + 0.0j]])
    band = passive.BandDetector(
        detector=_FakeDetector(lambda d: np.empty((0, 2)), snr_fn=lambda d: np.full(4, -99.0)),
        reported_snr_reference="global",
    )

    snr, _ = band.detect(data)

    expected = passive.beam_snr(data, percentile=10)
    np.testing.assert_allclose(snr, expected)
    assert not np.any(snr == -99.0)


def test_snr_percentile_selects_the_global_noise_floor(monkeypatch) -> None:
    """A higher percentile is a higher noise floor, so reported SNR falls."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[1.0 + 0.0j], [2.0 + 0.0j], [3.0 + 0.0j], [20.0 + 0.0j]])
    make = lambda pct: passive.BandDetector(  # noqa: E731
        detector=_FakeDetector(lambda d: np.empty((0, 2))),
        reported_snr_reference="global",
        snr_percentile=pct,
    )

    low, _ = make(10).detect(data)
    high, _ = make(90).detect(data)

    assert high.max() < low.max()


def test_snr_reference_does_not_change_what_is_detected(monkeypatch) -> None:
    """The option only sets what is reported; thresholding always uses the local estimate."""
    passive = _load_passive_detector_module(monkeypatch)
    data = np.array([[1.0 + 0.0j], [9.0 + 0.0j], [1.0 + 0.0j]])
    detections = np.array([[1.0, 12.0]])
    make = lambda ref: passive.BandDetector(  # noqa: E731
        detector=_FakeDetector(lambda d: detections), reported_snr_reference=ref
    )

    _, local_hits = make("local").detect(data)
    _, global_hits = make("global").detect(data)

    np.testing.assert_array_equal(local_hits, global_hits)


def test_unknown_snr_reference_is_rejected(monkeypatch) -> None:
    """A typo should name the valid options rather than silently pick one."""
    passive = _load_passive_detector_module(monkeypatch)
    band = passive.BandDetector(
        detector=_FakeDetector(lambda d: np.empty((0, 2))), reported_snr_reference="globl"
    )

    with pytest.raises(ValueError, match="reported_snr_reference must be one of"):
        band.detect(np.ones((4, 2)))


# --------------------------------------------------------------------------
# Per-scan steering bearings
# --------------------------------------------------------------------------


def _one_beam_zero_detector():
    """Return a fake detector that always detects beam 0, with an SNR of 1."""
    return _FakeDetector(detect_fn=lambda data: np.array([[0.0, 1.0]]))


def test_detections_follow_each_scans_own_bearings(monkeypatch) -> None:
    """An array-frame grid turns with the array, so beam 0's bearing can differ per scan."""
    passive = _load_passive_detector_module(monkeypatch)
    t1 = datetime(2026, 1, 1, 12, 0, 0)
    t2 = datetime(2026, 1, 1, 12, 0, 1)
    bearings = {t1: np.array([0.1, 0.2]), t2: np.array([0.9, 1.0])}
    data = np.array([[1.0 + 0.0j], [1.0 + 0.0j]])
    source = [
        (t, [SimpleNamespace(beamformed_data=data, timestamp=t, steering_bearings_rad=b)])
        for t, b in bearings.items()
    ]
    detector = passive.PassiveSonarDetector(
        detector=_one_beam_zero_detector(), sensor_data_gen=iter(source)
    )

    generated = list(detector.detections_gen())

    detected = [float(next(iter(detections)).state_vector[0, 0]) for _, detections in generated]
    assert detected == pytest.approx([0.1, 0.9])
    np.testing.assert_array_equal(detector.steering_bearings_history, [bearings[t1], bearings[t2]])


def test_steering_bearings_history_empty_before_any_detections(monkeypatch) -> None:
    """steering_bearings_history should be an empty array on a fresh detector."""
    passive = _load_passive_detector_module(monkeypatch)

    detector = passive.PassiveSonarDetector(
        detector=_one_beam_zero_detector(), sensor_data_gen=iter(())
    )

    assert detector.steering_bearings_history.shape == (0,)


def test_removed_fixed_grid_names_its_replacement(monkeypatch) -> None:
    """steering_azimuths_rad was removed in v0.6.0; bearings come from the sensor data."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)

    with pytest.raises(TypeError, match="PassiveSonarDetector.*steering_bearings_rad"):
        passive.PassiveSonarDetector(
            detector=_one_beam_zero_detector(),
            sensor_data_gen=iter([(timestamp, [])]),
            steering_azimuths_rad=np.array([0.4]),
        )


def test_detections_gen_raises_when_beams_have_no_bearings(monkeypatch) -> None:
    """Without bearings on the data or a fixed grid, detections cannot be placed."""
    passive = _load_passive_detector_module(monkeypatch)
    timestamp = datetime(2026, 1, 1, 12, 0, 0)
    sensor_data = SimpleNamespace(beamformed_data=np.array([[1.0 + 0.0j]]), timestamp=timestamp)
    detector = passive.PassiveSonarDetector(
        detector=_one_beam_zero_detector(), sensor_data_gen=iter([(timestamp, [sensor_data])])
    )

    with pytest.raises(ValueError, match="no steering_bearings_rad"):
        list(detector.detections_gen())


# --------------------------------------------------------------------------
# PassiveSonarDetector: interpolated bearings
# --------------------------------------------------------------------------


def _mainlobe_scan(peak_index, bearings_rad, num_frames=4, width_beams=1.5):
    """Sensor data whose beam power is one mainlobe peaking at a fractional beam index.

    The lobe is a parabola in dB against beam index, which is the shape the fit assumes, so a
    correct fit recovers ``peak_index`` exactly.
    """
    index = np.arange(len(bearings_rad), dtype=float)
    power_db = -3.0 * ((index - peak_index) / width_beams) ** 2
    amplitude = 10.0 ** (power_db / 20.0)
    return SimpleNamespace(
        beamformed_data=np.tile(amplitude[:, np.newaxis], (1, num_frames)).astype(complex),
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        steering_bearings_rad=np.asarray(bearings_rad, dtype=float),
    )


def _lobe_detector(passive, circular=False):
    """Return a real CFAR detector that fires on the lobe's strongest beam only."""
    algorithms = sys.modules["bluepebble.detector.algorithms"]
    return algorithms.CACFARDetector(
        num_guard_cells=4, num_training_cells=4, threshold_factor=2.0, circular=circular
    )


def _detected_bearings(passive, sensor_data, interpolate, circular=False):
    """Run a detector over one scan and return its detections' bearings, sorted."""
    detector = passive.PassiveSonarDetector(
        detector=_lobe_detector(passive, circular=circular),
        sensor_data_gen=iter([(sensor_data.timestamp, [sensor_data])]),
        interpolate_bearing=interpolate,
    )
    ((_, detections),) = list(detector.detections_gen())
    return sorted(float(d.state_vector[0, 0]) for d in detections)


def test_bearing_is_the_beam_centre_by_default(monkeypatch) -> None:
    """Without the option, a source between two beams is reported at the nearer beam's centre."""
    passive = _load_passive_detector_module(monkeypatch)
    bearings = np.radians(np.arange(0.0, 64.0, 2.0))

    (bearing,) = _detected_bearings(passive, _mainlobe_scan(15.3, bearings), interpolate=False)

    assert bearing == pytest.approx(bearings[15])


@pytest.mark.parametrize("peak_index", [15.0, 15.2, 15.49, 14.6, 20.75])
def test_interpolated_bearing_recovers_a_source_between_beams(monkeypatch, peak_index) -> None:
    """The fitted bearing is the source's, not the beam centre's, for evenly spaced beams."""
    passive = _load_passive_detector_module(monkeypatch)
    spacing = np.radians(2.0)
    bearings = spacing * np.arange(32.0)

    (bearing,) = _detected_bearings(passive, _mainlobe_scan(peak_index, bearings), True)

    assert bearing == pytest.approx(spacing * peak_index, abs=1e-9)


def test_interpolated_bearing_beats_the_beam_centre_for_a_sinc_mainlobe(monkeypatch) -> None:
    """A real mainlobe is not a parabola in dB, but the fit lands within a tenth of a beam."""
    passive = _load_passive_detector_module(monkeypatch)
    spacing = np.radians(1.0)
    bearings = spacing * np.arange(64.0)
    peak_index = 30.37
    # Uniform line array: a sinc mainlobe four beams wide between its first nulls.
    amplitude = np.sinc((np.arange(64.0) - peak_index) / 2.0)
    scan = SimpleNamespace(
        beamformed_data=np.tile(amplitude[:, np.newaxis], (1, 4)).astype(complex),
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        steering_bearings_rad=bearings,
    )

    centre = min(_detected_bearings(passive, scan, False), key=lambda b: abs(b - 0.53))
    fitted = min(_detected_bearings(passive, scan, True), key=lambda b: abs(b - 0.53))

    truth = spacing * peak_index
    assert abs(centre - truth) == pytest.approx(0.37 * spacing, abs=1e-9)
    assert abs(fitted - truth) < 0.1 * spacing


@pytest.mark.parametrize("peak_index", [20.3, 36.4, 36.6, 38.75])
def test_interpolated_bearing_follows_unevenly_spaced_beams(monkeypatch, peak_index) -> None:
    """With beams even in the sine of bearing, the fit reads bearing off the beams' own centres.

    The bearing is the straight line between the two beam centres either side of the peak, so
    it matches linear interpolation of bearing against beam index, and never leaves that pair.
    """
    passive = _load_passive_detector_module(monkeypatch)
    bearings = np.arcsin(np.linspace(-0.98, 0.98, 41))

    (fitted,) = _detected_bearings(passive, _mainlobe_scan(peak_index, bearings), True)

    assert fitted == pytest.approx(np.interp(peak_index, np.arange(41.0), bearings), abs=1e-9)
    assert bearings[int(peak_index)] <= fitted <= bearings[int(peak_index) + 1]


def test_interpolated_bearing_keeps_the_centre_of_an_edge_beam(monkeypatch) -> None:
    """A sweep that is not circular has no beam beyond its edge to fit with."""
    passive = _load_passive_detector_module(monkeypatch)
    bearings = np.radians(np.arange(0.0, 64.0, 2.0))
    detector = _lobe_detector(passive, circular=False)

    first = passive._detection_bearings(
        detector,
        _mainlobe_scan(0.3, bearings).beamformed_data,
        bearings,
        np.array([[0.0, 9.0]]),
        True,
    )
    last = passive._detection_bearings(
        detector,
        _mainlobe_scan(30.7, bearings).beamformed_data,
        bearings,
        np.array([[31.0, 9.0]]),
        True,
    )

    np.testing.assert_allclose(first, [bearings[0]])
    np.testing.assert_allclose(last, [bearings[31]])


def test_interpolated_bearing_fits_across_the_wrap_of_a_circular_sweep(monkeypatch) -> None:
    """On a full circle the last beam's neighbour is the first, across +/-180 degrees."""
    passive = _load_passive_detector_module(monkeypatch)
    num_beams = 36
    spacing = 2.0 * np.pi / num_beams
    bearings = -np.pi + spacing * np.arange(num_beams)  # beam 35 is at 170 degrees
    index = np.arange(num_beams, dtype=float)
    peak_index = 35.4  # 174 degrees, between the last beam and the first
    wrapped_distance = (index - peak_index + num_beams / 2) % num_beams - num_beams / 2
    amplitude = 10.0 ** (-3.0 * (wrapped_distance / 1.5) ** 2 / 20.0)
    scan = SimpleNamespace(
        beamformed_data=np.tile(amplitude[:, np.newaxis], (1, 4)).astype(complex),
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        steering_bearings_rad=bearings,
    )

    (bearing,) = _detected_bearings(passive, scan, interpolate=True, circular=True)

    assert bearing == pytest.approx(-np.pi + spacing * peak_index, abs=1e-9)


def test_interpolated_bearing_ignores_a_detection_that_is_not_a_peak(monkeypatch) -> None:
    """A cell on a slope keeps its beam centre: a parabola's vertex there can be far away."""
    passive = _load_passive_detector_module(monkeypatch)
    bearings = np.radians(np.arange(0.0, 20.0, 2.0))
    scan = _mainlobe_scan(5.0, bearings)
    raw_detections = np.array([[3.0, 9.0]])  # on the lobe's flank, two beams from its peak

    result = passive._detection_bearings(
        _lobe_detector(passive), scan.beamformed_data, bearings, raw_detections, True
    )

    np.testing.assert_allclose(result, [bearings[3]])


def test_interpolated_bearing_uses_the_detectors_frame_integration(monkeypatch) -> None:
    """The fit is made on the profile the detector thresholds, so a median ignores a spike."""
    passive = _load_passive_detector_module(monkeypatch)
    algorithms = sys.modules["bluepebble.detector.algorithms"]
    spacing = np.radians(2.0)
    bearings = spacing * np.arange(32.0)
    scan = _mainlobe_scan(15.3, bearings, num_frames=5)
    scan.beamformed_data[16, 0] = 30.0  # one frame's spike in the neighbouring beam
    raw_detections = np.array([[15.0, 9.0]])

    def fitted(frame_integration):
        detector = algorithms.CACFARDetector(
            num_guard_cells=4,
            num_training_cells=4,
            threshold_factor=2.0,
            circular=False,
            frame_integration=frame_integration,
        )
        return passive._detection_bearings(
            detector, scan.beamformed_data, bearings, raw_detections, True
        )[0]

    assert fitted("median") == pytest.approx(spacing * 15.3, abs=1e-9)
    assert fitted("mean") == pytest.approx(bearings[15])  # beam 16 now outranks beam 15

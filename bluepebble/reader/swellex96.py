"""The SWellEx-96 shallow-water experiment: constants, file parsers and event assembly.

In SWellEx-96 (https://swellex96.ucsd.edu, May 1996, off San Diego) the R/V Sproul towed
a deep and a shallow tonal projector past two seabed horizontal line arrays. Constants
are from the experiment's pages unless stated otherwise. :class:`SWellExEvent` assembles
event ``S5`` or ``S59`` (which adds a crossing surface ship) as seen by one HLA, from the
files ``docs/SWellEx96_examples/download_swellex96.py`` downloads.

Positions are ``x`` east, ``y`` north, ``z`` up about the array's element 1; depth
parameters are positive down. Times are UTC; source levels are dB re 1 uPa at 1 m, RMS.
"""

import csv
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import UnivariateSpline
from stonesoup.platform.base import FixedPlatform
from stonesoup.types.array import StateVector
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
from stonesoup.types.state import State

from ..arrays import SurveyedArray
from ..models.environment.sound_speed_profile import TabulatedSoundSpeedProfile
from ..platform.frames import LocalTangentFrame
from .groundtruth import resample_ground_truth_path
from .nmea import parse_position_sentence, split_sentence
from .sio import SIORecording

FloatArray: TypeAlias = NDArray[np.floating[Any]]

#: Where the data come from, named in errors when they are missing.
DOWNLOAD_SCRIPT = "docs/SWellEx96_examples/download_swellex96.py"

# ---------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------

#: Sampling rate of both HLAs.
SAMPLE_RATE_HZ = 3276.8

#: The site's "Sensor Calibration" for both HLAs. Taken as the gain from stored counts to
#: micropascals: ``level (dB re 1 uPa) = 20 log10(counts) + 78.67``.
CALIBRATION_DB = 78.67

#: Position of R/P FLIP during the experiment, which carried the VLA and TLA.
FLIP_LAT_DEG = 32.0 + 40.254 / 60.0
FLIP_LON_DEG = -(117.0 + 21.635 / 60.0)


@dataclass(frozen=True)
class ArrayInfo:
    """Published parameters of one SWellEx-96 horizontal line array.

    Attributes
    ----------
    name : str
        Display name.
    folder : str
        Sub-folder of each event's data directory holding the recording.
    file_suffix : str
        Recording file-name suffix, after the ``J<DDD><HH><MM>`` stem.
    positions_file : str
        File name of the element-position table.
    lat_deg, lon_deg : float
        Position of element 1, the southernmost element.
    water_depth_m : float
        Water depth at the array.
    aperture_m : float
        Published aperture.
    line_of_bearing_deg : float
        Compass bearing from element 1 to the last element.
    num_elements_total : int
        Elements in the array, good or bad. Bad elements are absent from the recordings.

    """

    name: str
    folder: str
    file_suffix: str
    positions_file: str
    lat_deg: float
    lon_deg: float
    water_depth_m: float
    aperture_m: float
    line_of_bearing_deg: float
    num_elements_total: int = 32


HLA_NORTH = ArrayInfo(
    name="HLA North",
    folder="HLA_North",
    file_suffix=".hla.north.sio",
    positions_file="positions_hlanorth.txt",
    lat_deg=32.0 + 39.24 / 60.0,
    lon_deg=-(117.0 + 21.72 / 60.0),
    water_depth_m=213.0,
    aperture_m=240.0,
    line_of_bearing_deg=34.5,
)
HLA_SOUTH = ArrayInfo(
    name="HLA South",
    folder="HLA_South",
    file_suffix=".hla.south.sio",
    positions_file="positions_hlasouth.txt",
    lat_deg=32.0 + 37.66 / 60.0,
    lon_deg=-(117.0 + 21.41 / 60.0),
    water_depth_m=198.0,
    aperture_m=255.0,
    line_of_bearing_deg=-43.0,
)
ARRAYS = {"north": HLA_NORTH, "south": HLA_SOUTH}

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

#: Tow depth of the deep source, J-15.
DEEP_SOURCE_DEPTH_M = 54.0
#: Tow depth of the shallow source, J-13.
SHALLOW_SOURCE_DEPTH_M = 9.0
#: Gaussian smoothing of the Bachman grid for ray tracing, m (standard deviation; about
#: 1.2 km full width at half maximum). The ray tracer follows the seabed's structure on
#: scales of a few hundred metres (about 5 m rms about a fitted plane between track and
#: array) too literally: rays focus and defocus as the source moves, and the traced level
#: swings 10-20 dB over a few hundred metres, against about 4 dB in the recordings. Sound
#: diffracts over such features. Tested on S59 HLA South, a plane or a flat seabed gives
#: 1-5 dB over a minute of track; 100 m smoothing (the Fresnel zone) still 9-14 dB; this
#: 3.7-4.7 dB, while keeping the regional shape of the isobaths.
BATHYMETRY_SMOOTHING_M = 500.0
#: Effective depth of a surface ship's radiated noise (propeller and hull), m. Not
#: published for either ship; a few metres is typical of a vessel of the Sproul's size.
SHIP_NOISE_DEPTH_M = 3.0

#: The deep source's T-49-13 pattern: five sets of 13 tones. The first ("high tonal
#: set") is projected at about 158 dB, the second at about 132 dB, and each later set
#: 4 dB below the one before.
T_49_13_SETS_HZ: tuple[tuple[float, ...], ...] = (
    (49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338, 388),
    (52, 67, 82, 97, 115, 133, 151, 169, 204, 238, 286, 341, 391),
    (55, 70, 85, 100, 118, 136, 154, 172, 207, 241, 289, 344, 394),
    (58, 73, 88, 103, 121, 139, 157, 175, 210, 244, 292, 347, 397),
    (61, 76, 91, 106, 124, 142, 160, 178, 213, 247, 295, 350, 400),
)
T_49_13_SET_LEVELS_DB: tuple[float, ...] = (158.0, 132.0, 128.0, 124.0, 120.0)

#: Every T-49-13 tone and its published source level, dB re 1 uPa at 1 m.
T_49_13: dict[float, float] = {
    float(frequency): level
    for tones, level in zip(T_49_13_SETS_HZ, T_49_13_SET_LEVELS_DB, strict=True)
    for frequency in tones
}

#: The shallow source's C-109-9S tones. Their levels are not published.
C_109_9S_HZ: tuple[float, ...] = (109, 127, 145, 163, 198, 232, 280, 335, 385)

#: Bins the original analyses used as representative of the noise field.
NOISE_FREQUENCIES_HZ: tuple[float, ...] = (
    62,
    77,
    92,
    107,
    125,
    143,
    161,
    179,
    214,
    248,
    296,
    351,
    401,
)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeoacousticLayer:
    """One layer of the published SWellEx-96 seabed model.

    Attentuation is in dB per metre per kHz, so in dB per wavelength it is
    ``attenuation_db_per_m_khz * c / 1000``.
    """

    name: str
    thickness_m: float | None
    top_speed_m_s: float
    bottom_speed_m_s: float
    density_g_cm3: float
    attenuation_db_per_m_khz: float

    @property
    def attenuation_db_per_wavelength(self) -> float:
        """Attenuation at the top of the layer, in dB per wavelength."""
        return self.attenuation_db_per_m_khz * self.top_speed_m_s / 1000.0


GEOACOUSTIC_MODEL: tuple[GeoacousticLayer, ...] = (
    GeoacousticLayer("sediment", 23.5, 1572.368, 1593.016, 1.76, 0.2),
    GeoacousticLayer("mudstone", 800.0, 1881.0, 3245.0, 2.06, 0.06),
    GeoacousticLayer("halfspace", None, 5200.0, 5200.0, 2.66, 0.02),
)


def _acoustic_halfspace(layer: GeoacousticLayer) -> dict[str, object]:
    return {
        "model": "acoustic",
        "compressional_speed_m_s": layer.top_speed_m_s,
        "density_g_cm3": layer.density_g_cm3,
        "compressional_attenuation_db_per_wavelength": layer.attenuation_db_per_wavelength,
    }


#: Single-halfspace seabeds for the ray tracer, which cannot model layers. ``sediment``
#: takes the top layer's properties and is the default: it is 23.5 m thick, several
#: wavelengths across the band. ``mudstone`` and ``rigid`` bracket it.
BOTTOM_MODELS: dict[str, dict[str, object]] = {
    "sediment": _acoustic_halfspace(GEOACOUSTIC_MODEL[0]),
    "mudstone": _acoustic_halfspace(GEOACOUSTIC_MODEL[1]),
    "rigid": {"model": "rigid"},
}

# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

#: MicroMariner clock lag behind UTC (1 min 3 s), from the GPS README.
MICROMARINER_LAG_S = 63.0


@dataclass(frozen=True)
class EventInfo:
    """Published parameters of one SWellEx-96 source-tow event.

    Attributes
    ----------
    name : str
        ``"S5"`` or ``"S59"``.
    file_stem : str
        ``J<DDD><HH><MM>`` stem of the HLA recordings, which is also their start time.
    day : date
        UTC date the event began.
    ctd_file : str
        CTD cast recommended for the event.
    description : str
        One-line summary.

    """

    name: str
    file_stem: str
    day: date
    ctd_file: str
    description: str


EVENTS = {
    "S5": EventInfo(
        name="S5",
        file_stem="J1312340",
        day=date(1996, 5, 10),
        ctd_file="i9605.prn",
        description="Northward tow along the 180-220 m isobaths; no loud interferers",
    ),
    "S59": EventInfo(
        name="S59",
        file_stem="J1341145",
        day=date(1996, 5, 13),
        ctd_file="i9620.prn",
        description="Northward tow along the 180 m isobath with a loop; loud interferer",
    ),
}

# ---------------------------------------------------------------------------
# File parsers
# ---------------------------------------------------------------------------


def read_array_positions(path: str | Path) -> tuple[NDArray[np.int_], FloatArray]:
    """Read a SWellEx-96 element-position table.

    The tab-delimited tables list ``Element North East Depth``, with north and east in
    metres from element 1. Only good elements are listed, in recording-channel order.

    Parameters
    ----------
    path : str or pathlib.Path
        ``positions_hlanorth.txt`` or ``positions_hlasouth.txt``.

    Returns
    -------
    tuple
        ``(element_numbers, positions)``: the element numbers, and positions of shape
        ``(3, N)`` as east, north and depth (positive below the surface) in metres, as
        the table gives them.

    """
    rows = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        try:
            rows.append([float(value) for value in fields[:4]])
        except (ValueError, IndexError):
            continue
    if not rows:
        raise ValueError(f"No element positions found in {path}")
    table = np.asarray(rows)
    if table.shape[1] != 4:
        raise ValueError(f"{path}: expected Element North East Depth columns")
    elements = np.rint(table[:, 0]).astype(int)
    positions = np.vstack([table[:, 2], table[:, 1], table[:, 3]])
    return elements, positions


def read_micromariner(
    path: str | Path, day: date | None = None
) -> tuple[list[datetime], FloatArray, FloatArray]:
    """Read a MicroMariner GPS log, correcting its clock to UTC.

    Lines read ``HH:MM   DD MM.MM N  DDD MM.MM W (Nav Receiver Data)``; the logger ran
    1 min 3 s behind UTC, which is added back here.

    Parameters
    ----------
    path : str or pathlib.Path
        A ``MM-DD-YY.txt`` file from ``gps/Sproul/MicroMariner``.
    day : date, optional
        UTC date of the log. Defaults to the date in the file name.

    Returns
    -------
    tuple
        ``(times, lat_deg, lon_deg)``.

    """
    path = Path(path)
    if day is None:
        month, dom, year = (int(part) for part in path.stem.split("-")[:3])
        day = date(1900 + year if year > 50 else 2000 + year, month, dom)
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    times, lats, lons = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 7 or ":" not in fields[0]:
            continue
        try:
            hour, minute = (int(part) for part in fields[0].split(":"))
            lat = float(fields[1]) + float(fields[2]) / 60.0
            lon = float(fields[4]) + float(fields[5]) / 60.0
        except ValueError:
            continue
        lat = -lat if fields[3].upper() == "S" else lat
        lon = -lon if fields[6].upper() == "W" else lon
        times.append(midnight + timedelta(hours=hour, minutes=minute, seconds=MICROMARINER_LAG_S))
        lats.append(lat)
        lons.append(lon)
    return times, np.asarray(lats), np.asarray(lons)


def read_pcode(
    path: str | Path, day: date | None = None
) -> tuple[list[datetime], FloatArray, FloatArray]:
    """Read the GGA fixes from a P-code GPS log.

    Parameters
    ----------
    path : str or pathlib.Path
        A ``M-DD-YYz.log`` file from ``gps/Sproul/PCode``.
    day : date, optional
        UTC date of the log. Defaults to the date in the file name.

    Returns
    -------
    tuple
        ``(times, lat_deg, lon_deg)``, in time order.

    """
    path = Path(path)
    if day is None:
        month, dom, year = (int(part.rstrip("zZ")) for part in path.stem.split("-")[:3])
        day = date(1900 + year if year > 50 else 2000 + year, month, dom)
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    fixes = []
    for line in path.read_text(errors="replace").splitlines():
        if "GGA" not in line[:7]:
            continue
        fix = parse_position_sentence(split_sentence(line.strip()))
        if fix is None or fix.utc_time_of_day_s is None:
            continue
        fixes.append(
            (midnight + timedelta(seconds=fix.utc_time_of_day_s), fix.lat_deg, fix.lon_deg)
        )
    fixes.sort(key=lambda item: item[0])
    return (
        [time for time, _, _ in fixes],
        np.array([lat for _, lat, _ in fixes]),
        np.array([lon for _, _, lon in fixes]),
    )


def read_range_file(path: str | Path, year: int = 1996) -> tuple[list[datetime], FloatArray]:
    """Read a ``SproulTo<array>.<event>.txt`` source-to-array range table.

    Times in these tables are the MicroMariner times corrected by one whole minute, as
    ``runS5.m`` does. Ranges are to element 1 of an HLA.

    Returns
    -------
    tuple
        ``(times, range_m)``.

    """
    times, ranges = [], []
    start = datetime(year, 1, 1, tzinfo=UTC)
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) < 4 or ":" not in fields[1]:
            continue
        try:
            day = int(fields[0])
            hour, minute = (int(part) for part in fields[1].split(":"))
            range_km = float(fields[3])
        except ValueError:
            continue
        times.append(start + timedelta(days=day - 1, hours=hour, minutes=minute))
        ranges.append(range_km * 1000.0)
    return times, np.asarray(ranges)


def read_interferer_radar(
    path: str | Path, day: date
) -> tuple[list[datetime], FloatArray, FloatArray]:
    """Read the S59 interferer fixes written by the download script.

    Returns
    -------
    tuple
        ``(times, lat_deg, lon_deg)``.

    """
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    times, lats, lons = [], [], []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            hour, minute = (int(part) for part in row["time_gmt"].split(":"))
            times.append(midnight + timedelta(hours=hour, minutes=minute))
            lats.append(float(row["lat_deg"]))
            lons.append(float(row["lon_deg"]))
    return times, np.asarray(lats), np.asarray(lons)


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


@dataclass
class SmoothTrack:
    """A smoothed horizontal track in the local frame.

    Attributes
    ----------
    label : str
        Where the fixes came from.
    start_time : datetime
        Time origin of ``times_s``.
    times_s : numpy.ndarray
        Fix times, seconds from ``start_time``.
    east_m, north_m : numpy.ndarray
        Raw fix positions.
    smoothing_m : float
        Assumed fix error the splines were fitted to.

    """

    label: str
    start_time: datetime
    times_s: FloatArray
    east_m: FloatArray
    north_m: FloatArray
    smoothing_m: float
    _splines: tuple[UnivariateSpline, UnivariateSpline] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Fit a cubic smoothing spline to each coordinate."""
        if self.times_s.size < 4:
            raise ValueError(f"{self.label}: need at least 4 fixes, got {self.times_s.size}")
        weight = np.full(self.times_s.shape, 1.0 / max(self.smoothing_m, 1e-3))
        self._splines = (
            UnivariateSpline(self.times_s, self.east_m, w=weight, k=3, s=self.times_s.size),
            UnivariateSpline(self.times_s, self.north_m, w=weight, k=3, s=self.times_s.size),
        )

    def position(self, times_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Smoothed ``(east_m, north_m)`` at ``times_s``."""
        east, north = self._splines
        return np.asarray(east(times_s), dtype=float), np.asarray(north(times_s), dtype=float)

    def velocity(self, times_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Smoothed ``(velocity_east, velocity_north)`` in m/s at ``times_s``."""
        east, north = self._splines
        return (
            np.asarray(east.derivative()(times_s), dtype=float),
            np.asarray(north.derivative()(times_s), dtype=float),
        )

    def as_path(self, interval_s: float = 10.0, metadata: dict | None = None) -> GroundTruthPath:
        """Return the smoothed track as a sparse ``[x, vx, y, vy, 0, 0]`` path."""
        times = np.arange(self.times_s[0], self.times_s[-1] + 1e-9, interval_s)
        east, north = self.position(times)
        velocity_east, velocity_north = self.velocity(times)
        states = [
            GroundTruthState(
                StateVector([east[i], velocity_east[i], north[i], velocity_north[i], 0.0, 0.0]),
                timestamp=self.start_time + timedelta(seconds=float(times[i])),
            )
            for i in range(times.size)
        ]
        path = GroundTruthPath(states)
        path.metadata.update({"label": self.label, **(metadata or {})})
        return path


def _local_track(
    frame: LocalTangentFrame,
    start_time: datetime,
    times: list[datetime],
    lat_deg: FloatArray,
    lon_deg: FloatArray,
    label: str,
    smoothing_m: float,
) -> SmoothTrack:
    east, north = frame.to_local(lat_deg, lon_deg)
    times_s = np.array([(time - start_time).total_seconds() for time in times])
    order = np.argsort(times_s)
    times_s, east, north = times_s[order], np.asarray(east)[order], np.asarray(north)[order]
    keep = np.concatenate([[True], np.diff(times_s) > 0])
    return SmoothTrack(label, start_time, times_s[keep], east[keep], north[keep], smoothing_m)


#: Quantisation of a MicroMariner fix (0.01 arc-minute), as a 1-sigma error in metres.
MICROMARINER_ERROR_M = 18.5 / np.sqrt(12.0)
#: Assumed 1-sigma error of a P-code fix.
PCODE_ERROR_M = 5.0


def read_sproul_track(
    gps_dir: str | Path,
    frame: LocalTangentFrame,
    start: datetime,
    end: datetime,
    margin_s: float = 300.0,
    max_gap_s: float = 120.0,
) -> SmoothTrack:
    """Return the R/V Sproul's smoothed track over a time window.

    Uses the 15 s P-code fixes where they cover the window, otherwise the minute-by-minute
    MicroMariner log (as Event S5 needs). The MicroMariner track runs about 60 m behind
    the P-code one along track, so fit a source's along-track offset from the acoustic
    data (``tow_lag_m`` in :meth:`SWellExEvent.source_paths`).

    Parameters
    ----------
    gps_dir : str or pathlib.Path
        The ``gps`` directory from ``gps.tar.gz``.
    frame : LocalTangentFrame
        Frame to express the track in.
    start, end : datetime
        Window of interest; ``margin_s`` is added either side.
    margin_s : float, optional
        Extra time either side of the window, so the smoothing spline is not pinned at
        its ends. Default 300 s.
    max_gap_s : float, optional
        Largest gap between P-code fixes still treated as covered. Default 120 s.

    Returns
    -------
    SmoothTrack
        The track, with its time origin at ``start``.

    """
    gps_dir = Path(gps_dir)
    lo, hi = start - timedelta(seconds=margin_s), end + timedelta(seconds=margin_s)

    def collect(files: list[Path], reader: Any) -> tuple[list[datetime], FloatArray, FloatArray]:
        times: list[datetime] = []
        lats: list[float] = []
        lons: list[float] = []
        for file in files:
            file_times, file_lats, file_lons = reader(file)
            for time, lat, lon in zip(file_times, file_lats, file_lons, strict=True):
                if lo <= time <= hi:
                    times.append(time)
                    lats.append(lat)
                    lons.append(lon)
        return times, np.asarray(lats), np.asarray(lons)

    pcode = collect(sorted((gps_dir / "Sproul" / "PCode").glob("*.log")), read_pcode)
    pcode_seconds = np.array([(time - start).total_seconds() for time in sorted(pcode[0])])
    covered = (
        pcode_seconds.size > 4
        and pcode_seconds[0] <= 0.0
        and pcode_seconds[-1] >= (end - start).total_seconds()
        and np.max(np.diff(pcode_seconds)) <= max_gap_s
    )
    if covered:
        return _local_track(frame, start, *pcode, "Sproul P-code GPS", PCODE_ERROR_M)

    micromariner = collect(
        sorted((gps_dir / "Sproul" / "MicroMariner").glob("*.txt")), read_micromariner
    )
    if len(micromariner[0]) < 4:
        raise ValueError(f"No Sproul GPS covers {start} to {end}")
    return _local_track(
        frame, start, *micromariner, "Sproul MicroMariner GPS", MICROMARINER_ERROR_M
    )


def tonal_metadata(frequencies_hz: tuple[float, ...] | list[float], levels_db: Any) -> dict:
    """Metadata a :class:`~.SyntheticAnthropogenicSignal` reads tones from.

    ``levels_db`` (scalar or per tone) are RMS source levels in dB re 1 uPa at 1 m. The
    amplitudes are ``sqrt(2)`` times the RMS pressure, since the array records the real
    part of the signal's complex carrier.
    """
    frequencies = np.asarray(frequencies_hz, dtype=float)
    levels = np.broadcast_to(np.asarray(levels_db, dtype=float), frequencies.shape)
    return {
        "frequencies_hz": frequencies,
        "levels_db": np.array(levels),
        "amplitudes_upa": np.sqrt(2.0) * 10.0 ** (levels / 20.0),
        "phases_rad": np.zeros_like(frequencies),
    }


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def _fixed_array(
    reference_m: FloatArray, offsets_m: FloatArray, timestamp: datetime
) -> SurveyedArray:
    """Mount a surveyed array on a fixed platform at ``reference_m``, shape ``(3,)``."""
    east, north, z = (float(value) for value in reference_m)
    platform = FixedPlatform(
        states=[State(StateVector([east, 0.0, north, 0.0, z, 0.0]), timestamp=timestamp)],
        position_mapping=[0, 2, 4],
    )
    array = SurveyedArray(sensor_offsets_m=offsets_m)
    # Stone Soup annotates add_sensor with Sensor, but it only needs a PlatformMountable.
    platform.add_sensor(array)  # pyrefly: ignore[bad-argument-type]
    return array


class SWellExEvent:
    """One SWellEx-96 event as recorded by one horizontal line array.

    Parameters
    ----------
    root : str or pathlib.Path
        The ``docs/SWellEx96`` directory written by the download script.
    event : {"S5", "S59"}
        Which event.
    array : {"north", "south"}
        Which HLA.
    ctd_file : str, optional
        CTD cast for the sound-speed profile. Defaults to the one the site recommends.
    calibration_db : float, optional
        Counts-to-micropascals gain applied to the recording. Default
        :data:`CALIBRATION_DB`; pass 0 to read raw counts.
    origin_lat_deg, origin_lon_deg : float, optional
        Origin of the local frame. Defaults to the selected array's element 1.
    shallow_source_level_db : float or sequence of float, optional
        Source level of the C-109-9S tones, which is not published. Default 125 dB,
        a placeholder until fitted from the data.
    heading_correction_deg : float, optional
        Rotation of the array about element 1, clockwise seen from above, from the
        published element positions to where the array really lay. Default 0. The
        published survey can be a few degrees off; the correction is fitted from the
        beam peak bearings of a source on a known track.

    Attributes
    ----------
    info : EventInfo
        Event parameters.
    array_info : ArrayInfo
        Array parameters.
    recording : SIORecording
        The array recording, in micropascals.
    frame : LocalTangentFrame
        Local frame everything is expressed in.
    element_numbers : numpy.ndarray
        Element number of each recording channel.
    array : SurveyedArray
        The array as published, mounted on a fixed platform at the first listed element:
        the geometry the processing chain steers with.
    true_array : SurveyedArray
        The array after ``heading_correction_deg``: the geometry the sound arrives on,
        and so the one to propagate to. The same object as ``array`` when there is no
        correction.

    Raises
    ------
    FileNotFoundError
        If ``root`` or the event's recording is missing, naming the download script.
    ValueError
        If ``event`` or ``array`` is unknown, or the element table and the recording
        disagree on the number of channels.

    """

    def __init__(
        self,
        root: str | Path,
        event: str = "S5",
        array: str = "north",
        ctd_file: str | None = None,
        calibration_db: float = CALIBRATION_DB,
        origin_lat_deg: float | None = None,
        origin_lon_deg: float | None = None,
        shallow_source_level_db: Any = 125.0,
        heading_correction_deg: float = 0.0,
    ) -> None:
        """Locate the event's files and assemble the recording and array."""
        if event not in EVENTS:
            raise ValueError(f"event must be one of {sorted(EVENTS)}, got {event!r}")
        if array not in ARRAYS:
            raise ValueError(f"array must be one of {sorted(ARRAYS)}, got {array!r}")
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"No SWellEx-96 data at {self.root}. Download it with {DOWNLOAD_SCRIPT}."
            )
        self.info = EVENTS[event]
        self.array_info = ARRAYS[array]
        self.ctd_file = ctd_file or self.info.ctd_file
        self.calibration_db = float(calibration_db)
        self.shallow_source_level_db = shallow_source_level_db

        recording_path = (
            self.root
            / "data"
            / event
            / self.array_info.folder
            / f"{self.info.file_stem}{self.array_info.file_suffix}"
        )
        if not recording_path.is_file():
            raise FileNotFoundError(
                f"{recording_path} is missing. Download event {event} with {DOWNLOAD_SCRIPT}."
            )
        self.recording = SIORecording(
            recording_path, SAMPLE_RATE_HZ, scale=10.0 ** (self.calibration_db / 20.0)
        )

        self.frame = LocalTangentFrame(
            origin_lat_deg=self.array_info.lat_deg if origin_lat_deg is None else origin_lat_deg,
            origin_lon_deg=self.array_info.lon_deg if origin_lon_deg is None else origin_lon_deg,
        )
        self.element_numbers, table = read_array_positions(
            self.root / "arrays" / self.array_info.positions_file
        )
        if table.shape[1] != self.recording.num_channels:
            raise ValueError(
                f"{self.array_info.positions_file} lists {table.shape[1]} elements but the "
                f"recording has {self.recording.num_channels} channels"
            )

        # The table gives east and north from element 1's published position, and depth
        # positive down. Mount the array at the first listed element, with z up.
        element1_east, element1_north = self.frame.to_local(
            self.array_info.lat_deg, self.array_info.lon_deg
        )
        reference = np.array(
            [
                float(element1_east) + table[0, 0],
                float(element1_north) + table[1, 0],
                -table[2, 0],
            ]
        )
        offsets = table - table[:, :1]
        offsets[2] = -offsets[2]
        self.array = _fixed_array(reference, offsets, self.recording.start_time)

        self.heading_correction_deg = float(heading_correction_deg)
        self.true_array = self.array
        if self.heading_correction_deg:
            # Clockwise from above is a negative rotation in east/north coordinates.
            angle = -np.deg2rad(self.heading_correction_deg)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            rotated = offsets.copy()
            rotated[:2] = rotation @ offsets[:2]
            self.true_array = _fixed_array(reference, rotated, self.recording.start_time)

    def __repr__(self) -> str:
        """Return a concise description of the event."""
        return f"SWellExEvent({self.info.name}, {self.array_info.name}, {self.recording!r})"

    # Timing

    @property
    def start_time(self) -> datetime:
        """UTC time of the first recorded sample."""
        return self.recording.start_time

    @property
    def end_time(self) -> datetime:
        """UTC time just after the last recorded sample."""
        return self.start_time + timedelta(seconds=self.recording.duration_s)

    # Geometry

    @property
    def element_positions_m(self) -> FloatArray:
        """Published element positions in the local frame, shape ``(3, N)``, z up."""
        state = self.array.get_platform_state_at(self.start_time)
        assert state is not None  # A fixed array has a state at every time.
        return np.asarray(state.array.state_vector, dtype=np.float64)

    # Environment

    @cached_property
    def ssp(self) -> TabulatedSoundSpeedProfile:
        """Sound-speed profile from the event's CTD cast."""
        return TabulatedSoundSpeedProfile.from_file(
            self.root / "env_data" / "ctds" / self.ctd_file
        )

    @property
    def bottom_models(self) -> dict[str, dict[str, object]]:
        """Candidate single-halfspace seabeds for the ray tracer; see :data:`BOTTOM_MODELS`."""
        return {name: dict(model) for name, model in BOTTOM_MODELS.items()}

    # Ground truth

    @cached_property
    def sproul_track(self) -> SmoothTrack:
        """Smoothed track of the R/V Sproul's GPS antenna over the recording."""
        return read_sproul_track(
            self.root / "nav" / "gps", self.frame, self.start_time, self.end_time
        )

    def source_paths(
        self,
        times_s: FloatArray | None = None,
        tow_lag_m: float = 0.0,
    ) -> list[GroundTruthPath]:
        """Ground truth for the deep (J-15) and shallow (J-13) sources.

        Both sources are placed ``tow_lag_m`` behind the GPS antenna along the ship's
        track; the tow geometry is not published, so the lag is left to be fitted.

        Parameters
        ----------
        times_s : numpy.ndarray, optional
            Times to sample, in seconds from the start of the recording. Defaults to every
            10 s.
        tow_lag_m : float, optional
            Distance of the sources behind the GPS antenna. Default 0.

        Returns
        -------
        list of GroundTruthPath
            ``[deep, shallow]``, each with tonal metadata on its path and every state.

        """
        if times_s is None:
            times_s = np.arange(0.0, self.recording.duration_s + 1e-9, 10.0)
        sparse = self.sproul_track.as_path()
        deep = tonal_metadata(list(T_49_13), list(T_49_13.values()))
        shallow = tonal_metadata(C_109_9S_HZ, self.shallow_source_level_db)
        paths = []
        for label, depth, tones in (
            ("J-15 deep source (T-49-13)", DEEP_SOURCE_DEPTH_M, deep),
            ("J-13 shallow source (C-109-9S)", SHALLOW_SOURCE_DEPTH_M, shallow),
        ):
            path = resample_ground_truth_path(
                sparse,
                times_s,
                self.start_time,
                depth_m=depth,
                aft_offset_m=tow_lag_m,
                state_metadata={
                    "position_mapping": [0, 2, 4],
                    "velocity_mapping": [1, 3, 5],
                    **tones,
                },
            )
            path.metadata.update({"label": label, "source_depth_m": depth, **tones})
            paths.append(path)
        return paths

    def sproul_noise_paths(
        self,
        times_s: FloatArray | None = None,
        offset_m: float = 0.0,
        depth_m: float = SHIP_NOISE_DEPTH_M,
    ) -> list[GroundTruthPath]:
        """Ground truth for the R/V Sproul's own radiated noise, at ``depth_m``.

        The tow ship is the loudest broadband source in Event S5. ``offset_m`` moves it
        along its track as for :meth:`source_paths`, which matters when the offset there is
        really a clock error in the GPS rather than a tow distance.
        """
        if times_s is None:
            times_s = np.arange(0.0, self.recording.duration_s + 1e-9, 10.0)
        path = resample_ground_truth_path(
            self.sproul_track.as_path(),
            times_s,
            self.start_time,
            depth_m=depth_m,
            aft_offset_m=offset_m,
        )
        path.metadata.update({"label": "R/V Sproul radiated noise", "source_depth_m": depth_m})
        return [path]

    @cached_property
    def interferer_track(self) -> SmoothTrack | None:
        """Track of the S59 surface-ship interferer from FLIP's radar, or ``None`` for S5."""
        if self.info.name != "S59":
            return None
        times, lat, lon = read_interferer_radar(
            self.root / "data" / "S59" / "interferer_radar.csv", self.info.day
        )
        return _local_track(self.frame, self.start_time, times, lat, lon, "S59 interferer", 50.0)

    def interferer_paths(
        self, times_s: FloatArray | None = None, depth_m: float = SHIP_NOISE_DEPTH_M
    ) -> list[GroundTruthPath]:
        """Ground truth for the S59 interferer at ``depth_m``; empty for S5."""
        track = self.interferer_track
        if track is None:
            return []
        if times_s is None:
            times_s = np.arange(0.0, self.recording.duration_s + 1e-9, 10.0)
        path = resample_ground_truth_path(
            track.as_path(), times_s, self.start_time, depth_m=depth_m
        )
        path.metadata.update({"label": "S59 interferer", "source_depth_m": depth_m})
        return [path]

    def ground_truth_paths(
        self, times_s: FloatArray | None = None, tow_lag_m: float = 0.0
    ) -> list[GroundTruthPath]:
        """Every known source: deep, shallow, and the S59 interferer."""
        return self.source_paths(times_s, tow_lag_m) + self.interferer_paths(times_s)

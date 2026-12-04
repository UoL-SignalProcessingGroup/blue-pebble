"""Decoders for recorded passive-sonar array data.

Each decoder turns a trial's files into a :class:`SonarRecording`, which
:class:`~bluepebble.simulator.RecordedPassiveSonarArraySimulator` plays back through
beamforming and detection. ``sio`` and ``swellex96`` read SWellEx-96; ``nmea`` and
``groundtruth`` turn navigation data into ground truth for any dataset.
"""

from .base import ArraySonarRecording, SonarRecording
from .groundtruth import (
    bearing_ground_truth_path,
    interpolate_ground_truth,
    resample_ground_truth_path,
    true_bearings_deg,
)
from .nmea import (
    PositionFix,
    parse_date,
    parse_latlon,
    parse_position_sentence,
    parse_time_of_day,
    split_sentence,
)
from .sio import (
    SIOHeader,
    SIORecording,
    read_sio_header,
    start_time_from_swellex_name,
    write_sio,
)
from .swellex96 import SWellExEvent

__all__ = [
    "ArraySonarRecording",
    "PositionFix",
    "SIOHeader",
    "SIORecording",
    "SWellExEvent",
    "SonarRecording",
    "bearing_ground_truth_path",
    "interpolate_ground_truth",
    "parse_date",
    "parse_latlon",
    "parse_position_sentence",
    "parse_time_of_day",
    "read_sio_header",
    "resample_ground_truth_path",
    "split_sentence",
    "start_time_from_swellex_name",
    "true_bearings_deg",
    "write_sio",
]

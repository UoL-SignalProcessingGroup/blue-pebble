"""Detector package public API."""

from ._theory import (
    FluctuationModel,
    NonFluctuating,
    RayleighFluctuation,
    ca_cfar_roc,
    os_cfar_roc,
)
from .active import (
    ActiveSonarDetector,
    matched_filter_power,
    matched_filter_scans_from_sensor_data,
)
from .algorithms import (
    CACFARDetector,
    DetectionAlgorithm,
    OSCFARDetector,
)
from .calibration import (
    NoiseCalibration,
    NoiseCalibrator,
    beamformed_scans_from_sensor_data,
)
from .metrics import (
    SweepResult,
    SweepSpec,
    estimate_effective_looks_per_frame,
    snr_linear_from_ground_truth_bearing,
    sweep_detection_parameter,
    sweep_detection_parameter_multiband,
)
from .passive import (
    BandDetector,
    MultibandPassiveSonarDetector,
    PassiveSonarDetector,
    beam_power,
    beam_snr,
)

__all__ = [
    "ActiveSonarDetector",
    "BandDetector",
    "CACFARDetector",
    "DetectionAlgorithm",
    "FluctuationModel",
    "MultibandPassiveSonarDetector",
    "NoiseCalibration",
    "NoiseCalibrator",
    "NonFluctuating",
    "OSCFARDetector",
    "PassiveSonarDetector",
    "RayleighFluctuation",
    "SweepResult",
    "SweepSpec",
    "beamformed_scans_from_sensor_data",
    "ca_cfar_roc",
    "estimate_effective_looks_per_frame",
    "matched_filter_power",
    "matched_filter_scans_from_sensor_data",
    "os_cfar_roc",
    "beam_power",
    "beam_snr",
    "snr_linear_from_ground_truth_bearing",
    "sweep_detection_parameter",
    "sweep_detection_parameter_multiband",
]

"""Signal package public API."""

from .active import ActiveSignal, CWSignal, LFMSignal
from .anthropogenic import (
    AnthropogenicSignal,
    ContinuousWaveSignal,
    RecordedAnthropogenicSignal,
    SpectrumLevelSignal,
    SyntheticAnthropogenicSignal,
)
from .base import Signal, SourceSignal
from .biological import (
    AlphaStableAmplitudes,
    AmplitudeDistribution,
    BiologicalSignal,
    LognormalAmplitudes,
    SnappingShrimpColonySignal,
)
from .random import (
    ColouredNoiseSignal,
    CrossSpectralNoiseSignal,
    RandomSignal,
    WhiteNoiseSignal,
    isotropic_coherence,
    power_law_psd,
)
from .spatial import (
    DirectionalNoiseField,
    IsotropicNoiseField,
    NoiseField,
    NoiseLobe,
    SpatialNoiseSignal,
)
from .utils import analytic_signal, apply_fade_in, apply_fade_out, compute_stft, inverse_stft

__all__ = [
    "Signal",
    "SourceSignal",
    "ActiveSignal",
    "CWSignal",
    "LFMSignal",
    "AmplitudeDistribution",
    "AlphaStableAmplitudes",
    "LognormalAmplitudes",
    "BiologicalSignal",
    "SnappingShrimpColonySignal",
    "RandomSignal",
    "WhiteNoiseSignal",
    "ColouredNoiseSignal",
    "CrossSpectralNoiseSignal",
    "isotropic_coherence",
    "power_law_psd",
    "NoiseField",
    "IsotropicNoiseField",
    "DirectionalNoiseField",
    "NoiseLobe",
    "SpatialNoiseSignal",
    "AnthropogenicSignal",
    "SyntheticAnthropogenicSignal",
    "RecordedAnthropogenicSignal",
    "SpectrumLevelSignal",
    "ContinuousWaveSignal",
    "analytic_signal",
    "compute_stft",
    "inverse_stft",
    "apply_fade_in",
    "apply_fade_out",
]

"""Ambient noise that is correlated between sensors according to where they are."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import j0
from stonesoup.base import Base, Property

from .._seed import _spawn_rng
from .base import ComplexArray, FloatArray, Signal
from .random import (
    _colour_bins,
    _colouring_factors,
    _crossfade_blocks,
    isotropic_coherence,
)

# The coherence table's frequency step is this fraction of c / aperture, the scale over which
# coherence varies with frequency. A bin takes its nearest entry, at most half a step away, which
# changes the coherence of isotropic noise, or of a lobe with its phase removed, by about 0.01.
_FREQUENCY_STEP_FRACTION = 1.0 / 16.0

# Factors are reused while no sensor separation has changed by more than this fraction of the
# shortest wavelength.
_GEOMETRY_TOLERANCE_WAVELENGTHS = 1e-3


def _separations(positions_m: FloatArray) -> FloatArray:
    """Return the distance between every pair of positions, shape ``(M, M)``."""
    return np.linalg.norm(positions_m[:, np.newaxis] - positions_m[np.newaxis, :], axis=-1)


@dataclass(frozen=True)
class _FieldComponent:
    """One independent part of a field, with the fast phase taken out of its coherence.

    The part's coherence is ``coherence`` times ``exp(j 2 pi f s . (p_i - p_j) / c)``, where
    ``s`` is ``phase_direction``. A narrow lobe's coherence turns quickly with frequency, almost
    all of it in that phase. The renderer applies the phase exactly at every bin, so it only has
    to tabulate the slowly varying rest.
    """

    fraction: float
    coherence: Callable[[FloatArray, FloatArray, float], NDArray]
    phase_direction: FloatArray | None = None


class NoiseField(Base, ABC):
    r"""How ambient noise power is spread over arrival direction.

    A field is the sum of independent plane waves from every direction :math:`\mathbf{u}` with
    density :math:`D(\mathbf{u})`, which integrates to one. Between sensors at
    :math:`\mathbf{p}_i` and :math:`\mathbf{p}_j` its coherence is

    .. math::

        \Gamma_{ij}(f) = \int D(\mathbf{u})
            e^{j 2 \pi f \mathbf{u} \cdot (\mathbf{p}_i - \mathbf{p}_j) / c} \, d\mathbf{u}

    Assumptions
    -----------
    - The noise is distant, so it arrives as plane waves with the same level at every sensor.
    - Sensors are omnidirectional; baffles are not applied.
    """

    @abstractmethod
    def coherence(
        self, frequencies_hz: FloatArray, element_positions_m: FloatArray, sound_speed_mps: float
    ) -> NDArray:
        """Return the coherence between sensors.

        Parameters
        ----------
        frequencies_hz : FloatArray
            Frequencies in Hz, shape ``(F,)``.
        element_positions_m : FloatArray
            Sensor positions, shape ``(M, 3)``.
        sound_speed_mps : float
            Sound speed at the array.

        Returns
        -------
        NDArray
            Coherence, real or complex, shape ``(F, M, M)`` with a unit diagonal.

        """

    def _geometry(self, element_positions_m: FloatArray) -> FloatArray:
        """Return what the coherence depends on: by default, positions relative to the first."""
        return element_positions_m - element_positions_m[0]

    def _components(self) -> list[_FieldComponent]:
        """Return the independent parts to render the field from, by default all of it."""
        return [_FieldComponent(1.0, self.coherence)]


class IsotropicNoiseField(NoiseField):
    r"""Noise arriving equally from every direction.

    With :math:`d` the distance between two sensors, the coherence is
    :math:`\operatorname{sinc}(2 f d / c)` for ``"spherical"`` noise, equal over all directions
    in 3D. For ``"cylindrical"`` noise, equal over all horizontal directions, it is
    :math:`J_0(2 \pi f d_h / c)` with :math:`d_h` the horizontal distance. [SN1]_

    References
    ----------
    .. [SN1] Cron, B. F. and Sherman, C. H. "Spatial-correlation functions for various
       noise models." Journal of the Acoustical Society of America 34(11), 1732-1736, 1962.

    """

    geometry: Literal["spherical", "cylindrical"] = Property(
        default="spherical",
        doc="``'spherical'`` for all directions, ``'cylindrical'`` for horizontal ones only",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the field and check its geometry."""
        super().__init__(*args, **kwargs)
        if self.geometry not in ("spherical", "cylindrical"):
            raise ValueError(
                f"geometry must be 'spherical' or 'cylindrical', not {self.geometry!r}"
            )

    def coherence(
        self, frequencies_hz: FloatArray, element_positions_m: FloatArray, sound_speed_mps: float
    ) -> FloatArray:
        """Return the coherence between sensors, as for :meth:`NoiseField.coherence`."""
        if self.geometry == "spherical":
            return isotropic_coherence(frequencies_hz, element_positions_m, sound_speed_mps)
        wavenumbers = 2.0 * np.pi * np.asarray(frequencies_hz, dtype=np.float64) / sound_speed_mps
        return j0(wavenumbers[:, None, None] * self._geometry(np.asarray(element_positions_m)))

    def _geometry(self, element_positions_m: FloatArray) -> FloatArray:
        """Return the distances between sensors, which turning the array does not change."""
        if self.geometry == "cylindrical":
            return _separations(element_positions_m[:, :2])
        return _separations(element_positions_m)


class NoiseLobe(Base):
    r"""A direction that ambient noise is concentrated around, such as a shipping lane's.

    The power density over direction :math:`\mathbf{u}` is a von Mises-Fisher distribution, the
    counterpart of a Gaussian on the sphere, about the lobe's direction
    :math:`\boldsymbol{\mu}`:

    .. math::

        D(\mathbf{u}) \propto e^{\kappa \boldsymbol{\mu} \cdot \mathbf{u}}, \qquad
        \kappa = \frac{\ln 2}{1 - \cos(w / 2)}

    with :math:`w` the full width between the directions at half the peak density. The lobe is
    round: it is as wide in elevation as in azimuth.
    """

    azimuth_rad: float = Property(
        doc="World azimuth the noise arrives from, in radians anticlockwise from +x",
    )
    half_power_width_rad: float = Property(
        doc="Full angle between the half-power directions, in radians, in (0, 2 pi]",
    )
    elevation_rad: float = Property(
        default=0.0,
        doc="Elevation the noise arrives from, in radians up from the horizontal, in "
        "[-pi/2, pi/2]",
    )
    weight: float = Property(default=1.0, doc="Power relative to the field's other lobes")

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the lobe and check its shape."""
        super().__init__(*args, **kwargs)
        if not np.isfinite(self.azimuth_rad):
            raise ValueError("azimuth_rad must be finite")
        if not 0.0 < self.half_power_width_rad <= 2.0 * np.pi:
            raise ValueError(
                f"half_power_width_rad ({self.half_power_width_rad}) must be in (0, 2 pi]"
            )
        if not abs(self.elevation_rad) <= np.pi / 2.0:
            raise ValueError(f"elevation_rad ({self.elevation_rad}) must be in [-pi/2, pi/2]")
        if not (self.weight > 0.0 and np.isfinite(self.weight)):
            raise ValueError(f"weight ({self.weight}) must be positive and finite")

    @property
    def direction(self) -> FloatArray:
        """Unit vector towards the direction the noise arrives from, shape ``(3,)``."""
        horizontal = np.cos(self.elevation_rad)
        return np.array(
            [
                horizontal * np.cos(self.azimuth_rad),
                horizontal * np.sin(self.azimuth_rad),
                np.sin(self.elevation_rad),
            ]
        )

    @property
    def concentration(self) -> float:
        r"""The von Mises-Fisher concentration :math:`\kappa`."""
        # 1 - cos(w / 2), written to keep its precision for narrow lobes.
        return float(np.log(2.0) / (2.0 * np.sin(self.half_power_width_rad / 4.0) ** 2))

    @property
    def _mean_direction(self) -> FloatArray:
        """The average of the arrival directions, shorter than a unit vector for wide lobes."""
        kappa = self.concentration
        return (1.0 / np.tanh(kappa) - 1.0 / kappa) * self.direction

    def coherence(
        self, frequencies_hz: FloatArray, element_positions_m: FloatArray, sound_speed_mps: float
    ) -> ComplexArray:
        """Return this lobe's coherence between sensors, as for :meth:`NoiseField.coherence`."""
        kappa = self.concentration
        offsets_m = element_positions_m[:, np.newaxis] - element_positions_m[np.newaxis, :]
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)[:, np.newaxis, np.newaxis]
        wavenumbers = 2.0 * np.pi * frequencies / sound_speed_mps
        # Gamma = sinhc(a) / sinhc(kappa), with a^2 = kappa^2 + excess.
        excess = -(wavenumbers**2) * np.sum(offsets_m**2, axis=-1) + 2j * kappa * wavenumbers * (
            offsets_m @ self.direction
        )
        a = np.sqrt(kappa**2 + excess)
        # sinh overflows for narrow lobes, so its growth exp(a - kappa) is taken out, and a - kappa
        # is found without subtracting two nearly equal numbers.
        growth = np.exp(excess / (a + kappa))
        small = np.abs(a) < 1e-8
        safe = np.where(small, 1.0, a)
        ratio = np.where(small, 2.0, -np.expm1(-2.0 * safe) / safe)
        return growth * ratio * kappa / -np.expm1(-2.0 * kappa)

    def _coherence_without_phase(
        self, frequencies_hz: FloatArray, element_positions_m: FloatArray, sound_speed_mps: float
    ) -> ComplexArray:
        """Return the coherence with the phase of a wave from the mean direction removed."""
        delays_s = element_positions_m @ self._mean_direction / sound_speed_mps
        phase = np.exp(-2j * np.pi * np.asarray(frequencies_hz)[:, np.newaxis] * delays_s)
        return (
            self.coherence(frequencies_hz, element_positions_m, sound_speed_mps)
            * phase[:, :, np.newaxis]
            * phase[:, np.newaxis, :].conj()
        )


class DirectionalNoiseField(NoiseField):
    r"""Anisotropic noise: lobes about chosen directions over an isotropic background.

    A lobe with direction :math:`\boldsymbol{\mu}` and concentration :math:`\kappa` has the
    coherence below, with :math:`\mathbf{r} = \mathbf{p}_i - \mathbf{p}_j` and
    :math:`k = 2 \pi f / c`:

    .. math::

        \Gamma_{ij}(f) = \frac{\operatorname{sinhc} a}{\operatorname{sinhc} \kappa}, \qquad
        a = \sqrt{\kappa^2 - k^2 |\mathbf{r}|^2
            + 2 j \kappa k \, \boldsymbol{\mu} \cdot \mathbf{r}}, \qquad
        \operatorname{sinhc} a = \frac{\sinh a}{a}

    which is the normalising constant of the von Mises-Fisher distribution [SN2]_ at a complex
    argument. It tends to :math:`\operatorname{sinc}(2 f |\mathbf{r}| / c)`, spherically
    isotropic noise, as :math:`\kappa \to 0`. The field's coherence is the average of its
    lobes' and its background's, weighted by their share of the power, so the level at a sensor
    does not depend on the directions.

    Directions are in the world frame, so they stay put as the array turns.

    Assumptions
    -----------
    - Those of :class:`NoiseField`.
    - The directions and shares are the same at every frequency.

    References
    ----------
    .. [SN2] Mardia, K. V. and Jupp, P. E. "Directional Statistics." Wiley, Chichester, 2000.
       Section 9.3.2.

    """

    lobes: Sequence[NoiseLobe] = Property(doc="Directions the noise is concentrated around")
    isotropic_fraction: float = Property(
        default=0.0,
        doc="Fraction of the power that is spherically isotropic, in [0, 1]; the lobes share "
        "the rest in proportion to their weights",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the field and check its shares."""
        super().__init__(*args, **kwargs)
        self.lobes = list(self.lobes)
        if not self.lobes:
            raise ValueError("lobes must hold at least one NoiseLobe")
        if not 0.0 <= self.isotropic_fraction <= 1.0:
            raise ValueError(f"isotropic_fraction ({self.isotropic_fraction}) must be in [0, 1]")

    def coherence(
        self, frequencies_hz: FloatArray, element_positions_m: FloatArray, sound_speed_mps: float
    ) -> ComplexArray:
        """Return the coherence between sensors, as for :meth:`NoiseField.coherence`."""
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        positions = np.asarray(element_positions_m, dtype=np.float64)
        background = isotropic_coherence(frequencies, positions, sound_speed_mps)
        total = (self.isotropic_fraction * background).astype(np.complex128)
        for lobe, fraction in zip(self.lobes, self._lobe_fractions(), strict=True):
            total += fraction * lobe.coherence(frequencies, positions, sound_speed_mps)
        return total

    def _lobe_fractions(self) -> FloatArray:
        """Return each lobe's fraction of the power."""
        weights = np.array([lobe.weight for lobe in self.lobes], dtype=np.float64)
        return (1.0 - self.isotropic_fraction) * weights / weights.sum()

    def _components(self) -> list[_FieldComponent]:
        """Return the background and each lobe, leaving out any with no power."""
        components = [_FieldComponent(self.isotropic_fraction, isotropic_coherence)]
        components += [
            _FieldComponent(float(fraction), lobe._coherence_without_phase, lobe._mean_direction)
            for lobe, fraction in zip(self.lobes, self._lobe_fractions(), strict=True)
        ]
        return [component for component in components if component.fraction > 0.0]


class SpatialNoiseSignal(Signal):
    r"""Gaussian ambient noise with a given spectrum and distribution over direction.

    Give one to a simulator as its ``noise_model``; the simulator supplies the sensor positions.
    With :math:`S(f)` the power spectral density (PSD) and :math:`\Gamma(f)` the field's
    coherence, factored as :math:`\Gamma = \mathbf{L}\mathbf{L}^H`, FFT bin :math:`k` is

    .. math::

        \mathbf{X}_k = \sqrt{N f_s S(f_k)} \, \mathbf{L}(f_k) \, \mathbf{z}_k

    with :math:`\mathbf{z}_k` unit complex Gaussian. The lobes and background of a
    :class:`DirectionalNoiseField` are generated separately and summed. Output is one-sided,
    like the waveform of a :class:`~bluepebble.signal.SourceSignal`: all of :math:`S` is at
    positive frequencies, and the real pressure is :math:`\sqrt{2} \operatorname{Re}\{x\}`.

    Assumptions
    -----------
    - Those of the :class:`NoiseField`.
    - The noise is Gaussian and stationary, and each call is independent of the last.
    - The array is still during a block. Its motion gives the noise no Doppler shift.

    Parameters
    ----------
    field : NoiseField
        How the noise is spread over direction.
    frequencies_hz, psd : numpy.ndarray
        One-sided PSD in amplitude squared per Hz at ascending frequencies, interpolated
        linearly; there is no noise outside them. :func:`power_law_psd` gives a power law.
    sound_speed_mps : float
        Sound speed at the array.

    Examples
    --------
    >>> frequencies = np.linspace(50.0, 1000.0, 200)
    >>> noise = SpatialNoiseSignal(
    ...     duration_s=1.0,
    ...     sampling_rate_hz=4000,
    ...     field=IsotropicNoiseField(),
    ...     frequencies_hz=frequencies,
    ...     psd=power_law_psd(frequencies, level_at_reference=1e4, exponent=-1.7),
    ...     sound_speed_mps=1500.0,
    ... )

    """

    field: NoiseField = Property(doc="How the noise is spread over direction")
    frequencies_hz: FloatArray = Property(doc="Frequencies of the PSD (Hz)")
    psd: FloatArray = Property(doc="One-sided PSD at each frequency (amplitude squared per Hz)")
    sound_speed_mps: float = Property(doc="Sound speed at the array (m/s)")
    amplitude_upa: float = Property(default=1.0, doc="Scale applied to the output amplitude")
    seed: int | None = Property(
        default=None, doc="Seed for the random number generator, as for :class:`RandomSignal`"
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Check the spectrum and seed the random number generator."""
        super().__init__(*args, **kwargs)
        self._rng = _spawn_rng(self.seed)
        self._psd_frequencies_hz = np.asarray(self.frequencies_hz, dtype=np.float64)
        self._psd = np.asarray(self.psd, dtype=np.float64)
        if self._psd_frequencies_hz.ndim != 1 or self._psd_frequencies_hz.size < 2:
            raise ValueError("frequencies_hz must be a 1-D array of at least two frequencies")
        if self._psd.shape != self._psd_frequencies_hz.shape:
            raise ValueError(
                f"psd shape {self._psd.shape} does not match "
                f"{self._psd_frequencies_hz.size} frequencies"
            )
        if not (
            np.all(np.isfinite(self._psd_frequencies_hz))
            and self._psd_frequencies_hz[0] >= 0.0
            and np.all(np.diff(self._psd_frequencies_hz) > 0.0)
        ):
            raise ValueError("frequencies_hz must be finite, non-negative and ascending")
        if not np.all(np.isfinite(self._psd) & (self._psd >= 0.0)):
            raise ValueError("psd must be finite and non-negative")
        if not self.sound_speed_mps > 0.0:
            raise ValueError(f"sound_speed_mps ({self.sound_speed_mps}) must be positive")
        # The last geometry's factors, with the geometry and band they were computed for.
        self._cached_geometry: FloatArray | None = None
        self._cached_band_hz = (np.nan, np.nan)
        self._cached_grid_hz: FloatArray = np.empty(0)
        self._cached_factors: list[NDArray] = []

    @staticmethod
    def _checked_positions(element_positions_m: FloatArray, ndim: int) -> FloatArray:
        """Return positions as floats, checking for ``(M, 3)``, or ``(B, M, 3)`` in blocks."""
        positions = np.asarray(element_positions_m, dtype=np.float64)
        if positions.ndim != ndim or positions.shape[-1] != 3 or 0 in positions.shape:
            expected = "(M, 3)" if ndim == 2 else "(blocks, M, 3)"
            raise ValueError(
                f"element_positions_m must have shape {expected}, not {positions.shape}"
            )
        if not np.all(np.isfinite(positions)):
            raise ValueError("element_positions_m must be finite")
        return positions

    def _same_geometry(self, first: FloatArray, second: FloatArray) -> bool:
        """Return whether two field geometries give the same coherence, to within tolerance."""
        tolerance_m = (
            _GEOMETRY_TOLERANCE_WAVELENGTHS * self.sound_speed_mps / self._psd_frequencies_hz[-1]
        )
        return first.shape == second.shape and bool(np.all(np.abs(first - second) <= tolerance_m))

    def _factors(
        self,
        components: list[_FieldComponent],
        positions_m: FloatArray,
        band_hz: tuple[float, float],
    ) -> tuple[FloatArray, list[NDArray]]:
        """Return each component's coherence factors over a band, and their frequencies."""
        geometry = self.field._geometry(positions_m)
        if (
            self._cached_geometry is None
            or self._cached_band_hz != band_hz
            or not self._same_geometry(geometry, self._cached_geometry)
        ):
            low, high = band_hz
            aperture_m = float(_separations(positions_m).max())
            steps = (high - low) * aperture_m / (_FREQUENCY_STEP_FRACTION * self.sound_speed_mps)
            grid_hz = np.linspace(low, high, int(np.ceil(steps)) + 1)
            self._cached_factors = [
                _colouring_factors(component.coherence(grid_hz, positions_m, self.sound_speed_mps))
                for component in components
            ]
            self._cached_grid_hz = grid_hz
            self._cached_band_hz = band_hz
            self._cached_geometry = geometry
        return self._cached_grid_hz, self._cached_factors

    def generate_at(
        self,
        element_positions_m: FloatArray,
        num_samples: int | None = None,
        demodulation_frequency_hz: float = 0.0,
    ) -> ComplexArray:
        """Generate noise at sensors in the given positions.

        Parameters
        ----------
        element_positions_m : FloatArray
            Sensor positions in the world frame, shape ``(M, 3)``.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples`` when ``None``.
        demodulation_frequency_hz : float, optional
            Physical frequency of 0 Hz in the output: the carrier for complex baseband data.

        Returns
        -------
        ComplexArray
            Noise of shape ``(M, num_samples)``.

        """
        positions = self._checked_positions(element_positions_m, ndim=2)
        n = num_samples if num_samples is not None else self.num_samples
        num_sensors = positions.shape[0]
        if n == 0:
            return np.zeros((num_sensors, 0), dtype=np.complex128)

        fs = float(self.sampling_rate_hz)
        frequencies = np.fft.fftfreq(n, 1.0 / fs) + demodulation_frequency_hz
        # The band the output can hold, set by the sampling rate so that it is the same for
        # every block length.
        low = max(self._psd_frequencies_hz[0], demodulation_frequency_hz - fs / 2.0)
        high = min(self._psd_frequencies_hz[-1], demodulation_frequency_hz + fs / 2.0)
        bins = np.flatnonzero((frequencies >= low) & (frequencies <= high))
        spectrum = np.zeros((num_sensors, n), dtype=np.complex128)
        if bins.size == 0:
            return spectrum
        bins = bins[np.argsort(frequencies[bins])]
        band_frequencies = frequencies[bins]

        # Only relative positions matter, and large coordinates would cost the phases precision.
        positions = positions - positions[0]
        components = self.field._components()
        grid_hz, factors = self._factors(components, positions, (float(low), float(high)))
        nearest = np.searchsorted(0.5 * (grid_hz[:-1] + grid_hz[1:]), band_frequencies)
        shape = (num_sensors, bins.size)
        coloured = np.zeros(shape, dtype=np.complex128)
        for component, factor in zip(components, factors, strict=True):
            white = (
                self._rng.standard_normal(shape) + 1j * self._rng.standard_normal(shape)
            ) / np.sqrt(2.0)
            part = np.sqrt(component.fraction) * _colour_bins(factor, nearest, white)
            if component.phase_direction is not None:
                delays_s = positions @ component.phase_direction / self.sound_speed_mps
                part *= np.exp(2j * np.pi * delays_s[:, np.newaxis] * band_frequencies)
            coloured += part
        psd = np.interp(band_frequencies, self._psd_frequencies_hz, self._psd)
        scale = self.amplitude_upa * np.sqrt(n * fs * psd)  # E|X_k|^2 = N fs S
        spectrum[:, bins] = coloured * scale
        return np.fft.ifft(spectrum, axis=1)

    def generate_blocks(
        self,
        element_positions_m: FloatArray,
        block_times_s: FloatArray,
        num_samples: int | None = None,
    ) -> ComplexArray:
        """Generate continuous noise at sensors that move relative to one another or turn.

        Independent blocks, one per geometry, are joined with power-complementary crossfades.
        Geometries the field cannot tell apart need no join and are rendered as one block.

        Parameters
        ----------
        element_positions_m : FloatArray
            Sensor positions at each block's centre, shape ``(B, M, 3)``.
        block_times_s : FloatArray
            Ascending centre time of each block, in seconds from the start, shape ``(B,)``.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples`` when ``None``.

        Returns
        -------
        ComplexArray
            Noise of shape ``(M, num_samples)``.

        """
        positions = self._checked_positions(element_positions_m, ndim=3)
        times_s = np.asarray(block_times_s, dtype=np.float64)
        if times_s.shape != positions.shape[:1] or np.any(np.diff(times_s) <= 0.0):
            raise ValueError("block_times_s must give one ascending centre time per block")
        n = num_samples if num_samples is not None else self.num_samples
        geometries = [self.field._geometry(block) for block in positions]
        if all(self._same_geometry(geometry, geometries[0]) for geometry in geometries[1:]):
            return self.generate_at(positions[0], num_samples=n)
        return _crossfade_blocks(
            lambda block, length: self.generate_at(positions[block], num_samples=length),
            times_s,
            np.arange(n) / float(self.sampling_rate_hz),
            np.zeros((positions.shape[1], n), dtype=np.complex128),
        )

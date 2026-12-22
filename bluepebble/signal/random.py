"""Stochastic signal generation models for sensor arrays."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from stonesoup.base import Property

from .._seed import _spawn_rng
from .base import ComplexArray, FloatArray, Signal

SampleT = TypeVar("SampleT", np.float64, np.complex128)


class RandomSignal(Signal, ABC):
    """Abstract base class for stochastic signal generation models.

    These models generate random signals that can be applied either as spatially
    distributed signals across the entire sensor array, or as part of a localized
    source's radiated signature. The base class is agnostic to the deployment
    mode—subclasses implement the signal generation, and the simulator determines
    spatial distribution.

    Parameters
    ----------
    amplitude_upa : float
        The signal amplitude (e.g., in µPa).
    duration_s : float
        Duration of the signal in seconds.
    sampling_rate_hz : int
        Sampling rate in Hertz.
    seed : int or None, optional
        Seed for the random number generator. When ``None`` (default), defers
        to the global seed set by ``bluepebble.set_seed()`` if called, otherwise
        non-deterministic. Provide an integer for a reproducible independent stream.

    """

    amplitude_upa: float = Property(doc="The signal amplitude (e.g., in µPa)")
    seed: int | None = Property(
        default=None,
        doc="Seed for the random number generator. ``None`` defers to the global seed set by "
        "``bluepebble.set_seed()`` if called, otherwise gives non-deterministic output; "
        "an explicit integer always produces a reproducible independent stream.",
    )

    def __init__(self, *args, **kwargs) -> None:
        """Initialise and seed the random number generator."""
        super().__init__(*args, **kwargs)
        self._rng = _spawn_rng(self.seed)

    def _generate_unit_white_noise(
        self, num_sensors: int, num_samples: int | None = None
    ) -> ComplexArray:
        """Generate standard complex white noise with unit power.

        Parameters
        ----------
        num_sensors : int
            The number of sensors in the array.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples``.

        Returns
        -------
        ComplexArray
            Complex array of shape ``(num_sensors, num_samples)`` with unit
            power.

        """
        n = num_samples if num_samples is not None else self.num_samples
        # Generate real and imaginary parts from a standard normal distribution
        # and scale by 1/sqrt(2) to ensure the total power is 1.
        return (
            self._rng.standard_normal((num_sensors, n))
            + 1j * self._rng.standard_normal((num_sensors, n))
        ) / np.sqrt(2)

    @abstractmethod
    def generate(self, num_sensors: int = 1, num_samples: int | None = None) -> ComplexArray:
        """Generate a signal array. This must be implemented by subclasses.

        Parameters
        ----------
        num_sensors : int, optional
            The number of sensors in the array. Defaults to 1.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples`` when ``None``.

        Returns
        -------
        ComplexArray
            Signal matrix of shape ``(num_sensors, num_samples)``.

        """


class WhiteNoiseSignal(RandomSignal):
    """Generates complex white Gaussian noise with a flat power spectrum.

    Parameters
    ----------
    amplitude_upa : float
        The signal amplitude (e.g., in µPa).
    duration_s : float
        Duration of the signal in seconds.
    sampling_rate_hz : int
        Sampling rate in Hertz.

    """

    def generate(self, num_sensors: int = 1, num_samples: int | None = None) -> ComplexArray:
        """Generate a complex white Gaussian noise array.

        Parameters
        ----------
        num_sensors : int, optional
            The number of sensors in the array. Defaults to 1.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples`` when ``None``.

        Returns
        -------
        ComplexArray
            Complex white-noise matrix of shape ``(num_sensors, num_samples)``.

        """
        white_noise = self._generate_unit_white_noise(num_sensors, num_samples)
        return self.amplitude_upa * white_noise


class ColouredNoiseSignal(RandomSignal):
    """Generates complex coloured noise using FFT filtering.

    This class generates noise with a power spectral density proportional to 1/f^alpha.

    Parameters
    ----------
    spectral_exponent : float
        The power-law exponent for the noise spectrum (e.g., -1 for pink noise, -2 for red/brownian
        noise).
    amplitude_upa : float
        The signal amplitude (e.g., in µPa).
    duration_s : float
        Duration of the signal in seconds.
    sampling_rate_hz : int
        Sampling rate in Hertz.

    """

    spectral_exponent: float = Property(
        doc="The power-law exponent for the noise spectrum (e.g., -1 for pink noise, -2 for "
        "red/brownian noise)."
    )

    def generate(self, num_sensors: int = 1, num_samples: int | None = None) -> ComplexArray:
        """Generate a complex coloured noise array.

        Parameters
        ----------
        num_sensors : int, optional
            The number of sensors in the array. Defaults to 1.
        num_samples : int or None, optional
            Number of samples to generate. Defaults to ``self.num_samples`` when ``None``.

        Returns
        -------
        ComplexArray
            Complex coloured-noise matrix of shape ``(num_sensors, num_samples)``,
            normalised to the specified amplitude.

        """
        n = num_samples if num_samples is not None else self.num_samples
        # 1. Generate the base white noise with a flat spectrum
        white_noise = self._generate_unit_white_noise(num_sensors, n)

        # 2. Get the corresponding frequencies for the FFT
        freqs = np.fft.fftfreq(n)

        # 3. Create a frequency-domain filter based on the spectral exponent.
        #    The filter exponent is half the power exponent because we are filtering amplitude,
        #    not power (Power ∝ Amplitude^2).
        #    np.errstate suppresses the RuntimeWarning from 0.0 ** negative_exponent at the DC
        #    bin; the resulting inf/nan is corrected in the next step.
        with np.errstate(divide="ignore", invalid="ignore"):
            filter_gain = np.abs(freqs) ** (self.spectral_exponent / 2.0)

        # The DC bin (f=0) evaluates to 0^(alpha/2), which is 0 for positive alpha and inf/nan
        # for negative alpha. Either way the power-law shape is undefined at DC. We set the DC
        # gain to 1 so the bin passes through unattenuated — a pragmatic convention that avoids
        # a singularity. The consequence is that the DC component of the output is not shaped
        # by spectral_exponent and will retain the amplitude of the underlying white noise after
        # normalisation. This is generally negligible for acoustic signals.
        filter_gain[freqs == 0] = 1

        # 4. Apply the filter by multiplying in the frequency domain
        fft_white_noise = np.fft.fft(white_noise, axis=1)
        fft_coloured_noise = fft_white_noise * filter_gain

        # 5. Transform back to the time domain via Inverse FFT
        coloured_noise = np.fft.ifft(fft_coloured_noise, axis=1)

        # 6. Normalise the generated noise to have unit power
        power = np.mean(np.abs(coloured_noise) ** 2)
        normalised_coloured_noise = coloured_noise / np.sqrt(power)

        # 7. Scale to the desired amplitude
        return self.amplitude_upa * normalised_coloured_noise


def power_law_psd(
    frequencies_hz: FloatArray,
    level_at_reference: float,
    exponent: float,
    reference_frequency_hz: float = 1000.0,
) -> FloatArray:
    """Return the power-law PSD ``level * (f / f_ref) ** exponent``."""
    ratio = np.asarray(frequencies_hz, dtype=np.float64) / reference_frequency_hz
    return float(level_at_reference) * ratio**exponent


def isotropic_coherence(
    frequencies_hz: FloatArray,
    element_positions_m: FloatArray,
    sound_speed_mps: float,
) -> FloatArray:
    """Return the 3D isotropic noise coherence ``sinc(2 f d / c)``, shape ``(F, M, M)``.

    ``element_positions_m`` has shape ``(M,)`` for a line array or ``(M, 3)`` for any other.

    References
    ----------
    .. [CS1] Cron, B. F. and Sherman, C. H. "Spatial-correlation functions for various
       noise models." Journal of the Acoustical Society of America 34(11), 1732-1736, 1962.

    """
    positions = np.asarray(element_positions_m, dtype=np.float64)
    if positions.ndim == 1:
        separations = np.abs(positions[:, np.newaxis] - positions[np.newaxis, :])
    elif positions.ndim == 2 and positions.shape[1] == 3:
        separations = np.linalg.norm(positions[:, np.newaxis] - positions[np.newaxis, :], axis=-1)
    else:
        raise ValueError(
            f"element_positions_m must have shape (M,) or (M, 3), not {positions.shape}"
        )
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    return np.sinc(2.0 * frequencies[:, None, None] * separations[None] / sound_speed_mps)


def _colouring_factors(table: NDArray) -> NDArray:
    """Factor each cross-spectrum ``S`` as ``L L^H``, allowing rank deficiency."""
    hermitian = 0.5 * (table + table.conj().swapaxes(-1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    # L = V sqrt(lambda), with rounding-error negative eigenvalues clipped to zero.
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))[..., np.newaxis, :]


def _colour_bins(colouring: NDArray, nearest: NDArray[np.intp], white: NDArray) -> NDArray:
    """Colour white bins ``(M, K)``, bin ``k`` by table entry ``nearest[k]``, which is sorted."""
    coloured = np.empty_like(white)
    # nearest is sorted, so each table entry colours one contiguous run of bins.
    run_edges = np.searchsorted(nearest, np.arange(len(colouring) + 1))
    for entry, (start, stop) in enumerate(zip(run_edges[:-1], run_edges[1:], strict=True)):
        if start < stop:
            coloured[:, start:stop] = colouring[entry] @ white[:, start:stop]
    return coloured


def _crossfade_blocks(
    render_block: Callable[[int, int], NDArray[SampleT]],
    block_times_s: FloatArray,
    times_s: FloatArray,
    output: NDArray[SampleT],
) -> NDArray[SampleT]:
    """Add independent noise blocks to ``output``, each weighted by a root-triangular window.

    ``render_block(block, num_samples)`` returns one block's noise. The triangles between
    neighbouring block centres sum to one, so the power is steady across each join.
    """
    num_blocks = len(block_times_s)
    for block in range(num_blocks):
        # One at this block's centre, zero at its neighbours', linear between.
        weight = np.interp(times_s, block_times_s, np.eye(num_blocks)[block])
        occupied = np.flatnonzero(weight > 0.0)
        if occupied.size == 0:
            continue
        # Render only the span this block contributes to.
        first, last = int(occupied[0]), int(occupied[-1]) + 1
        output[:, first:last] += render_block(block, last - first) * np.sqrt(weight[first:last])
    return output


class CrossSpectralNoiseSignal(Signal):
    r"""Real Gaussian array noise with a prescribed one-sided cross-spectral density.

    Each table entry is factored as :math:`\mathbf{S} = \mathbf{L}\mathbf{L}^H` and FFT bin
    :math:`k` is :math:`\sqrt{N f_s / 2}\,\mathbf{L}(f_k)\,\mathbf{z}_k`, with
    :math:`\mathbf{z}_k` unit complex Gaussian. Several tables, one per time block, are
    joined with power-complementary crossfades. The output is real, so this is not a complex
    :class:`RandomSignal` noise model.

    Assumptions
    -----------
    - Gaussian and stationary within each block.
    - Each FFT bin takes the nearest table entry; there is no power outside the table.

    Parameters
    ----------
    frequencies_hz : numpy.ndarray
        Ascending table frequencies, shape ``(F,)``, in Hz.
    csd : numpy.ndarray
        Cross-spectral density, shape ``([B,] F, M, M)``, in amplitude squared per Hz.
    block_times_s : numpy.ndarray, optional
        Centre time of each block, required when ``csd`` has a block axis.
    gain_times_s, gain_db : numpy.ndarray, optional
        Broadband gain history, interpolated in dB.
    seed : int or None, optional
        Seed for the random number generator, as for :class:`RandomSignal`.

    """

    amplitude_upa: float = Property(default=1.0, doc="Scale applied to the output amplitude")
    frequencies_hz: FloatArray = Property(default=None, doc="Frequency grid of the table (Hz)")
    csd: ComplexArray = Property(default=None, doc="One-sided cross-spectral density table")
    block_times_s: FloatArray | None = Property(
        default=None,
        doc="Centre time of each cross-spectral block, in seconds from the start",
    )
    gain_times_s: FloatArray | None = Property(default=None, doc="Times of the gain history (s)")
    gain_db: FloatArray | None = Property(default=None, doc="Broadband gain history (dB)")
    seed: int | None = Property(default=None, doc="Seed for the random number generator")

    def __init__(self, *args, **kwargs) -> None:
        """Validate the table, factor it and seed the random number generator."""
        super().__init__(*args, **kwargs)
        self._rng = _spawn_rng(self.seed)
        if self.frequencies_hz is None or self.csd is None:
            raise ValueError("CrossSpectralNoiseSignal needs both frequencies_hz and csd")
        self._table_frequencies_hz = np.asarray(self.frequencies_hz, dtype=np.float64)
        table = self._with_block_axis(np.asarray(self.csd, dtype=np.complex128))
        num_frequencies = self._table_frequencies_hz.size
        _, num_entries, num_rows, num_cols = table.shape
        if num_entries != num_frequencies or num_rows != num_cols:
            raise ValueError(
                f"csd shape {table.shape} does not match {num_frequencies} frequencies"
            )
        self._num_table_sensors = num_rows
        self._colouring = _colouring_factors(table)

    def _with_block_axis(self, table: ComplexArray) -> ComplexArray:
        """Return the table as ``(B, F, M, M)``, checking it against ``block_times_s``."""
        if table.ndim == 3:
            if self.block_times_s is not None and np.size(self.block_times_s) != 1:
                raise ValueError("A single cross-spectrum takes at most one block time")
            return table[np.newaxis]
        if table.ndim != 4:
            raise ValueError("csd must have shape ([blocks,] frequencies, sensors, sensors)")
        if self.block_times_s is None or np.size(self.block_times_s) != table.shape[0]:
            raise ValueError("block_times_s must give one centre time per block")
        return table

    def _times_s(self, num_samples: int) -> FloatArray:
        """Return the sample times in seconds."""
        return np.arange(num_samples) / float(self.sampling_rate_hz)

    def _table_bins(self, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the FFT bins covered by the table and the nearest table entry of each."""
        frequencies = np.fft.rfftfreq(num_samples, 1.0 / self.sampling_rate_hz)
        table = self._table_frequencies_hz
        # The table covers half a step beyond its first and last entries.
        half_step = 0.5 * float(np.median(np.diff(table))) if table.size > 1 else 0.0
        low, high = table[0] - half_step, table[-1] + half_step
        bins = np.flatnonzero((frequencies >= low) & (frequencies <= high))
        midpoints = 0.5 * (table[:-1] + table[1:])
        return bins, np.searchsorted(midpoints, frequencies[bins])

    def _render_block(self, block: int, num_samples: int) -> FloatArray:
        """Render one realisation of a block's cross-spectrum."""
        bins, nearest = self._table_bins(num_samples)
        num_sensors = self._num_table_sensors
        shape = (num_sensors, bins.size)
        white = (
            self._rng.standard_normal(shape) + 1j * self._rng.standard_normal(shape)
        ) / np.sqrt(2.0)

        spectrum = np.zeros((num_sensors, num_samples // 2 + 1), dtype=np.complex64)
        spectrum[:, bins] = _colour_bins(self._colouring[block], nearest, white)

        scale = np.sqrt(num_samples * self.sampling_rate_hz / 2.0)  # E|X_k|^2 = N fs S / 2
        return np.fft.irfft(spectrum * scale, n=num_samples, axis=1)

    def generate(self, num_sensors: int = 1, num_samples: int | None = None) -> FloatArray:
        """Return real noise, shape ``(num_sensors, num_samples)``."""
        if num_sensors != self._num_table_sensors:
            raise ValueError(
                f"The table describes {self._num_table_sensors} sensors, not {num_sensors}"
            )
        n = num_samples if num_samples is not None else self.num_samples

        if self._colouring.shape[0] == 1:
            output = self._render_block(0, n)
        else:
            output = _crossfade_blocks(
                self._render_block,
                np.asarray(self.block_times_s, dtype=np.float64),
                self._times_s(n),
                np.zeros((self._num_table_sensors, n)),
            )

        if self.gain_times_s is not None and self.gain_db is not None:
            gain_db = np.interp(self._times_s(n), self.gain_times_s, self.gain_db)
            output = output * 10.0 ** (gain_db / 20.0)
        return output * self.amplitude_upa

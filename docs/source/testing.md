# Testing

The automated test suite is deterministic and lightweight. It focuses on numerical behaviour, validation logic and public interfaces that can be exercised without a full Stone Soup runtime. Most external tooling is mocked, but the suite includes a small number of `rtrs` smoke tests that run when the package is available.

To see the current test inventory:

```bash
pytest --collect-only -q
```

## How the suite is structured

- The tests are primarily unit tests, with a few light integration-style checks.
- `tests/support.py` provides small Stone Soup and Blue Pebble stubs so modules can be imported in isolation.
- Optional external dependencies are usually mocked rather than executed.
- The tests prefer explicit expected values and deterministic assertions over broad random coverage. Statistical checks, such as achieved false-alarm rates, use fixed seeds and tolerances sized to their sampling error.

## Coverage by area

### Package API

`tests/test_package_api.py`

- public names exposed by `bluepebble`
- lazy submodule import and caching through `__getattr__`
- rejection of unknown attributes

### Signal models and utilities

`tests/test_signal_utils.py`, `tests/test_signal_base.py`, `tests/test_signal_models.py`, `tests/test_signal_anthropogenic.py`, `tests/test_signal_one_sided.py`, `tests/test_signal_biological.py`, `tests/test_signal_shrimp_colony.py`, `tests/test_signal_active.py`, `tests/test_signal_cross_spectral.py`, `tests/test_signal_spatial.py`

- STFT utilities, inverse-STFT round-trip behaviour and fade helpers
- `analytic_signal`: no negative-frequency power for even and odd lengths, a cosine against its
  complex exponential, the real part and RMS kept, and the documented loss at 0 Hz
- source waveform padding, truncation and shape checks
- ambient-noise helpers
- isotropic noise: spherical and cylindrical coherence against integration over directions,
  the generated noise's level and coherence at passband and baseband, no negative-frequency
  power, and coherence factors reused until the array changes shape
- directional noise: lobe coherence against integration over directions, the plane-wave and
  isotropic limits, level independent of direction, and the frequency table's error on a long
  array
- anthropogenic source synthesis from each source's metadata
- the ship sources as one-sided waveforms: no negative-frequency power for even and odd
  lengths, complex RMS at the stated tonal, noise and recording levels, the tonal's power
  within its bandwidth against the Gaussian filter's closed form, noise slope and band edges,
  tonal phase as a rotation of the complex envelope, the recorded ship's real part against
  the recording, and tonals or noise ranges outside the sampled band rejected
- whale call templates and call sequences, and the whale's base signal as a one-sided waveform
  with the RMS of its real pressure
- the snapping shrimp colony: median window level against the requested level, the
  unit-energy snap, a snap's real part against its Butterworth pulse, no negative-frequency
  power, band power, Poisson snap counts and parameter checks
- active pulses: CW tone, level and phase; LFM sweep, edge taper and configuration checks
- baseband pulses against the passband pulse mixed down by its carrier, and the baseband
  sampling-rate checks

### Seed management

`tests/test_seed.py`

- `set_seed` and `get_rng` behaviour and accessibility via `bluepebble`
- reproducibility of independent RNG streams spawned from a global seed
- per-instance seed override and non-deterministic default behaviour
- cross-signal-type reproducibility from a single `set_seed` call
- biological source waveforms following the global seed and an explicit per-instance seed

### Beamforming and array resolution

`tests/test_beamformer.py`, `tests/test_sigproc_resolution.py`

- delay-and-sum domain validation, input-shape checks and zero-delay behaviour
- shading normalisation and rejection of zero-sum shading
- time- and frequency-domain steering of a baseband plane wave with `f0` at its carrier, the
  baseband beam pattern against the passband one, and passband output pinned to v0.8.0
- STFT short-input and overlap edge cases
- MVDR validation, finite output on deterministic inputs, and multiband output matching separate single-band runs
- the default band of the STFT beamformers: 0 Hz and up for passband data, negative
  frequencies integrated only on request, every bin for baseband data, and the bin count that
  bandwidth normalisation divides by
- steering delays and array-axis wrapping at ±π
- mainlobe width against the textbook beamwidth, and the CFAR windows derived from it
- steering at an elevation: bit-identical horizontal delays at zero elevation, sin(e) and cos(e) scaling on vertical and horizontal lines, mirror pairing below the horizontal, and a broadband plane wave located in bearing and elevation by a crossed array

### Matched filtering

`tests/test_sigproc_matchedfilter.py`

- the correlation peak at the echo delay with the echo's energy, and agreement with scipy's direct correlation
- multi-channel rows filtered independently, and the replica taper
- shape validation, and parabolic peak interpolation recovering an exact vertex

### Environment models

`tests/test_environment_models.py`

- sound-speed profile handling for negative depths
- gridded sound-speed profile generation
- flat, wedge and seamount bathymetry

`tests/test_sound_speed_equations.py`

- the Mackenzie, Coppens, UNESCO, Del Grosso and NPL equations against published check values
- depth-to-pressure conversion, regional corrections and valid-range warnings
- Copernicus data evaluated with each equation, including the potential-to-in-situ temperature conversion

### Detection

`tests/test_detector_algorithms.py`, `tests/test_detector_algorithms_validation.py`, `tests/test_detector_cfar_correctness.py`, `tests/test_detector_noise_calibration.py`, `tests/test_detector_passive.py`, `tests/test_detector_multiband.py`, `tests/test_detector_metrics.py`, `tests/test_detector_active.py`

- CA-CFAR and OS-CFAR construction, validation and the two threshold modes (fixed `threshold_factor`, or `target_pfa` with a noise calibration)
- closed-form thresholds and detection probabilities pinned to published values (Rohling; Gandhi and Kassam; Chalabi)
- noise-floor estimators against brute-force references, and achieved false-alarm rates by quadrature and direct simulation
- noise calibration: exact recovery on i.i.d. Gamma data, generalised Pareto tail extrapolation, and held-out Pfa on correlated noise
- peak consolidation, including clusters that straddle the ±180° wrap
- passive and multiband detector wiring from beamformed data to Stone Soup detections with `Bearing` state vectors
- interpolated passive bearings: exact recovery of a parabolic mainlobe between beams, a sinc mainlobe to within a tenth of a beam, beams spaced evenly in sine, the ±180° wrap, edge beams, and the detector's own frame integration
- active detection on simulated pings: monostatic range within c/(2B), bearing and range from beams,
  the bistatic range sum, a minimum range, held-out Pfa after calibrating on noise-only pings,
  rejection of wrapping CFAR, unbeamformed multi-channel data and resized beams, and a baseband
  ping detected at the passband ping's beam and range
- timestep metrics, parameter sweeps and theoretical ROC helpers

### Plotting helpers

`tests/test_plotter.py`

- axis-scaling and layout helper functions
- spectrogram validation and figure construction, and the PSD of a one-sided tone against
  its power and against the real pressure it stands for
- ROC/PR plotting and combined subplot behaviour
- bearing-time records: wrapped bearings, overlays, legend grouping, the mathematical, true and relative bearing conventions, and time increasing up the plot
- world plotting validation and stationary-platform rendering

### Propagation models

`tests/test_propagation_models.py`

- analytic cylindrical and spherical propagation formulas
- sensor delay calculation and rejection of invalid attenuation factors
- `rtrs` option validation, missing-package behaviour, transmission loss and spectrum transfer functions
- real `rtrs` smoke tests for scalar and per-frequency transmission loss and broadband transfer functions

`tests/test_propagation_absorption.py`

- Thorp's absorption formula against each of its terms worked by hand, and its symmetry in
  frequency

`tests/test_propagation_bellhop.py`, `tests/test_scattering_models.py`

- Bellhop environment and bathymetry files, arrivals parsing (including phase), world-to-depth
  conversion, invalid geometry and executable errors, using a stub executable
- Bellhop as a spectrum propagation model: transfer functions summed from arrivals (conjugate at
  negative frequencies), receivers mapped to their grid points, no-arrival sensors, run counts
  per receiver geometry, and `propagate` loss and travel time
- seawater absorption, using a stub executable: each bin of a full FFT grid absorbed by its own
  amount over the path length read from the imaginary delay, the `propagate` loss, results
  without absorption unchanged from v0.8.0, and rejection of unknown formulas
- with `bellhopcxx` on `PATH` (skipped otherwise, as in CI): direct and surface-reflected paths
  against spherical spreading and the image source; transfer functions against the analytic
  Lloyd's mirror field; bottom-reflection phase against the Rayleigh coefficient; shared and
  per-sensor runs agreeing over a flat bottom; Bellhop's own Thorp absorption against
  `thorp_db_per_km` over straight paths; path lengths against the analytic arc of a ray in a
  linear profile out to 60 km; arrivals otherwise unchanged by absorption; and, with rtrs
  installed, Bellhop against a converged rtrs in the same sediment half-space
- constant target strength gain and its frequency independence

### Simulators

`tests/test_simulator_acoustic.py`, `tests/test_simulator_modules.py`

- behavioural checks for passive and broadband simulator outputs, including noise-only runs and absent targets
- simulator base-class helpers for model resolution, target lookup, noise shaping, beamforming and sensor payloads
- discrete simulator source-signal resolution and timestep validation
- continuous STFT and fractional-delay simulator interpolation, fading and reconstruction branches

`tests/test_simulator_mixed_sources.py`

- a one-sided source beside another one-sided, real or two-sided source in one STFT run,
  checked by superposition against each source's own run

`tests/test_simulator_one_sided.py`

- a one-sided ship through the STFT, fractional-delay and discrete simulators: the first
  sensor's waveform against the source delayed and spread, power against the source's power
  over range squared, no negative-frequency power at the sensors, and a beamformed peak at
  its bearing over the default band with delay-and-sum and MVDR

`tests/test_simulator_spatial_noise.py`

- isotropic noise at its stated level and coherence through the discrete, STFT,
  fractional-delay, active and channel-filter simulators, following an array that changes shape,
  with steady power where noise blocks are joined
- a noise lobe beamformed at its world bearing before and after the array turns

`tests/test_simulator_biological.py`

- a biological source through the STFT, fractional-delay and discrete simulators: beamformed peak
  at its true bearing, spherical spreading with range, and arrival order across the array
- the shared source lifecycle (`compute_stft`, `reset`)
- a snapping shrimp colony's bearing and median scan level against spherical spreading, and a
  colony sharing an STFT run with a synthetic ship: each at its own bearing, signals adding
  exactly and powers adding to within the sources' correlation

`tests/test_simulator_active.py`

- active echoes at the monostatic round-trip delay and the bistatic range sum, including a
  sonobuoy receiving a hull array's ping, with the out leg traced from transmitter to target
- echo level against the sonar equation with spherical spreading, and baffle gains on
  transmit and receive
- an LFM matched-filter peak, per-sensor delays across a line array, no wrap-around of late
  echoes, and silence from targets that cannot be heard
- default ping times, a missing transmitter state, seeded noise and settings validation
- baseband runs against the passband run mixed down and decimated, an LFM's aliasing, the
  echo's delay and carrier phase, the beamformer `f0` check, matched-filter straddle loss at
  low sampling rates, and passband output pinned to v0.8.0
- with `bellhopcxx` on `PATH`: the direct echo against spherical spreading, a bistatic
  sonobuoy echo, and a baseband run against the passband run with and without absorption
- with rtrs installed: the direct echo against spherical spreading

### Towed-array models

`tests/test_towedarray_models.py`, `tests/test_arrays_base.py`

These run against the real Stone Soup platform and mounting classes.

- the tow chain: the layout astern, sensors following the tow point's path round a corner,
  positions depending on the distance towed and not the step lengths, a move of zero length, a
  change of tow depth, a cable no longer than its drop hanging straight down, dropping the path
  behind the last sensor, and looking up beyond the kept path
- sonar platform depth, mounting arrays and the move cascade to them
- array mounting, sensor layout, `mounting_offset` as the tow point, state capture and heading
  wrapping at ±π
- platform and sensor path retrieval
- following the tow point's path: the removed `cable_segment_length_m`, the cable nodes' spacing
  and depth, moving on a straight course, every node and sensor on the platform's track through
  a turn at its distance along it, and the array on the new course once towed through the turn
- the towed array's forward axis and baffle gains

`tests/test_bowarray.py`, `tests/test_flankarray.py`, `tests/test_sonobuoy.py`

- bow dome layout on its sphere, mounting depth, forward-facing normals, axis and history through
  a turn
- cylindrical bow layout against a 440-sensor check case, a sector as a subset of the full ring,
  outward normals, baffling of the staves facing away from a contact, the pitch checks, and
  more than two positional arguments refused
- flank panels per side: rotation offset, outward normals, grid layout and reference, the
  bow-to-tow-point fit check, and configuration errors
- sonobuoy hydrophone position and depth sign, and `SingleSensorArray` on a plain Stone Soup platform
- sensor spacing checks (touching sensors, grating-lobe limit)
- `RigidArray`'s reference point matching Stone Soup's own mounted position, and the heading of a
  fixed platform

`tests/test_hydrophone.py`

- a hydrophone before it joins an array: no position or history, and refusing a second array
- each array's `sensors`: one hydrophone per sensor, the same list on every access, and each
  position the sensor's column of the array state, for a towed and a surveyed array
- a sensor's history following a towed array's captured states, skipping times before mounting,
  and a rigid array's sensor moving with the platform

### Benchmarks

`tests/test_benchmarks.py`

- the delay-and-sum benchmark script running at minimal sizes and saving its outputs

### Types

`tests/test_types_sensordata.py`

- `PassiveSonarSensorData` construction, defaults and multiband band-label validation
- `ActiveSonarSensorData` construction and waveform shape validation
- the `demodulation_frequency_hz` default and storage on both payloads
- types package public API exports

## Current gaps

The main areas not yet covered well are:

- real end-to-end runs with a full Stone Soup installation, from simulation through to tracking (the tutorials exercise this path, but they run only in the docs build)
- stronger numerical checks on MVDR, such as beam patterns against known steering responses
- execution of the examples, which the docs build renders without running

## Running the tests

From a configured development environment:

```bash
pytest
```

With coverage, as CI runs it on Python 3.12:

```bash
pytest --cov=bluepebble --cov-report=term-missing --cov-fail-under=55
```

Useful targeted runs:

```bash
pytest tests/test_detector_algorithms.py
pytest tests/test_detector_noise_calibration.py
pytest tests/test_propagation_models.py
pytest tests/test_simulator_acoustic.py
```

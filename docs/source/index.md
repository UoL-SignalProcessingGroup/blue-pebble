# Blue Pebble

**Blue Pebble** is a research-oriented simulation framework for underwater acoustic sensing, covering passive and active sonar: acoustic propagation modelling, beamforming, matched filtering, detection, and multi-target tracking.

Designed as a plugin for [Stone Soup](https://stonesoup.rtfd.io/), Blue Pebble supports research in:

- Underwater acoustics
- Passive and active sonar signal processing
- Towed, hull-mounted and sonobuoy array modelling
- Acoustic propagation modelling
- Beamforming and detection theory
- Target tracking and data association

> **Naming conventions:** The project is referred to as **Blue Pebble** throughout documentation. The repository and PyPI package use the hyphenated form **blue-pebble** (e.g., `pip install blue-pebble`). Within Python code, the package is imported as **bluepebble** (e.g., `import bluepebble`).

New to Blue Pebble? Start with the {doc}`Getting Started tutorial <auto_tutorials/getting_started>`.

---

## Research Applications

Blue Pebble is intended for controlled, simulation-based studies, including:

- Evaluation of tracking and data association algorithms  
- End-to-end sonar performance analysis  
- Synthetic dataset generation for validation  
- Sensitivity analysis of propagation effects on detection and estimation  

---

## Architecture

Blue Pebble follows a modular design that separates physical modelling from signal processing and tracking logic. Core components include:

- **Platform dynamics** - Kinematic modelling of ownship, targets, and arrays  
- **Acoustic propagation** - Pluggable propagation backends (analytical or external solvers)  
- **Signal generation** - Source modelling and noise synthesis  
- **Beamforming** - Array processing algorithms  
- **Detection** - Measurement formation and statistical thresholding  
- **Tracking** - Integration with Stone Soup estimators and data association  

This separation enables systematic experimentation across modelling assumptions and algorithmic choices without tightly coupling components.

---

## Features

Implemented capabilities include:

- Multi-body kinematic modelling for flexible towed arrays
- Bow, flank and single-sensor arrays mounted on a platform, and sonobuoys
- Acoustic propagation, from analytical spreading laws to ray tracing with rtrs or Bellhop, with Thorp seawater absorption in Bellhop
- Environments built from analytical profiles or measured bathymetry and sound-speed data
- Source and noise synthesis, including biological, anthropogenic and ownship noise, and isotropic or directional ambient noise
- Delay-and-sum and MVDR (Minimum Variance Distortionless Response) beamforming, single-band or multiband, steered in bearing and elevation
- Active sonar: CW and LFM pulses, target scattering, monostatic and bistatic echoes at passband or complex baseband, and matched filtering
- CFAR (Constant False Alarm Rate) detection in bearing for passive sonar and in range for active sonar, calibrated from noise or with a fixed threshold, with performance metrics
- Detections that feed straight into Stone Soup trackers
- Plotting utilities for bearing-time records, world geometry and detector performance
- Gallery-based tutorials and worked examples

```{toctree}
:maxdepth: 2
:caption: Contents

installation
auto_tutorials/index
auto_examples/index
api/index
development
testing
profiling
citation
roadmap
```

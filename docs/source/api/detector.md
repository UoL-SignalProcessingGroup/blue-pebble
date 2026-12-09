# `bluepebble.detector`

Public detector algorithms, detector metrics helpers, and passive and active sonar detector
entrypoints.

```{eval-rst}
.. automodule:: bluepebble.detector
   :members:
```

## Shared CFAR detector behaviour

`CACFARDetector` and `OSCFARDetector` share their threshold modes, noise calibration and peak
consolidation through a common base class, documented here.

```{eval-rst}
.. autoclass:: bluepebble.detector.algorithms._CFARDetectorBase
   :members: detect, detection_snr_map, integrated_power
```

## Bearing of a passive detection

By default `PassiveSonarDetector` and `BandDetector` report the centre of the detecting beam, so
a bearing is only as fine as the beam spacing. A slowly moving source also keeps the same beam
for many scans, which makes its bearing error repeat and then jump, and a tracker that assumes
independent errors then estimates bearing rate poorly.

Set `interpolate_bearing=True` to report the fitted peak of beam power instead. A parabola is
fitted to the frame-integrated power, in dB, of the detecting beam and its two neighbours, and
the bearing is read off the straight line between the detecting beam's centre and its neighbour
on the peak's side. The reported bearing therefore always lies between two adjacent beam
centres.

- The fit assumes one source dominates the three beams and that at least three beams sample
  the mainlobe.
- Between neighbouring beams, bearing is taken to vary linearly with beam index. That is exact
  for beams evenly spaced in bearing. For beams evenly spaced in its sine, the error grows
  towards endfire.
- A detection on the edge beam of a sweep that is not circular, or one that is not a local
  maximum of beam power, keeps its beam centre.
- The default is `False`, which leaves existing results unchanged.

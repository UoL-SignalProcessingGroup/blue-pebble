# `bluepebble.arrays`

Sensor arrays mounted on or towed behind a platform. A platform hosts arrays, and each array
hosts its sensors. Arrays use Stone Soup's own mounting: mount one with the platform's
`add_sensor`, and its `mounting_offset` places the array's reference point relative to the
platform's reference point (here, the bow).

## Mounting arrays

```python
from stonesoup.types.array import StateVector
from stonesoup.types.state import State

from bluepebble.arrays import BowArray, FlankArray, TowedArray
from bluepebble.platform import SonarPlatform, Sonobuoy

ship = SonarPlatform(states=..., position_mapping=[0, 2, 4], transition_models=...,
                     transition_times=...)

# A towed array has its own dynamics; its mounting_offset is the tow point.
ship.add_sensor(TowedArray(num_sensors=64, cable_length_m=200.0, sensor_spacing_m=1.0,
                           array_depth_m=-60.0, mounting_offset=StateVector([-40.0, 0.0, 0.0])))

# Rigid arrays: geometry follows the platform's state at each time.
ship.add_sensor(BowArray(dome_radius_m=1.5, azimuth_extent_rad=2.1, elevation_extent_rad=0.5,
                         sensor_spacing_m=0.2, sensor_size_m=0.1, freq_max_hz=3000.0,
                         mounting_offset=StateVector([0.0, 0.0, -3.0])))
for side, y in (("port", 5.0), ("starboard", -5.0)):
    ship.add_sensor(FlankArray(side=side, aperture_length_m=20.0, sensor_spacing_m=0.2,
                               sensor_size_m=0.1, freq_max_hz=3000.0,
                               mounting_offset=StateVector([-15.0, y, -4.0])))

# A sonobuoy is a fixed platform with an omnidirectional hydrophone below it.
buoy = Sonobuoy(states=State(StateVector([2000.0, 0.0, 0.0])), position_mapping=[0, 1, 2],
                hydrophone_depth_m=50.0)

ship.move(t)
ship.arrays  # (TowedArray, BowArray, FlankArray, FlankArray)
```

Mount a towed array before the flank panels so their footprint is checked against its tow point.

## Sensors

Every array holds one `Hydrophone` per sensor in `sensors`, in sensor order. The array sets each
hydrophone's position, and the hydrophone only reads it.

```python
towed = ship.arrays[0]
towed.sensors[0].position  # current world-frame position, shape (3, 1)
towed.sensors[0].states    # one state per captured timestamp
```

A hydrophone's `position` and `states` are rebuilt from the array on each read, so code that
runs every step should read `towed.array.state_vector`, which holds every sensor's position at
once. Response and self-noise models will be added to `Hydrophone` later.

## Tow cable

By default a towed array's cable is one rigid link, so the first sensor swings about the tow point
at the end of a straight cable. Give `cable_segment_length_m` to let the cable bend: it becomes a
chain of equal links no longer than that, and each link follows the one ahead as the sensors do.

```python
TowedArray(num_sensors=64, cable_length_m=800.0, sensor_spacing_m=1.0, array_depth_m=-60.0,
           cable_segment_length_m=10.0)
```

The difference shows after a turn and grows with the cable's length. A bending cable follows the
platform round the turn, so the array comes onto the new course once it has been towed through
it. A rigid cable swings the array round slowly instead, and a long one keeps it off the new
course for many times longer. The cable is kinematic, with no drag or tension, and
`TowedArray.cable_nodes` gives its current shape.

## Bow array shapes

`BowArray` lays its sensors on a spherical dome (the default, above) or on a cylinder of vertical
staves, each facing outwards. A cylinder takes `height_m` in place of `elevation_extent_rad`, and
an `azimuth_extent_rad` of 2π gives a full ring. See
{ref}`sphx_glr_auto_examples_comparing_bow_array_shapes.py` for both layouts.

```python
import numpy as np

# 40 staves of 11 sensors; azimuth_extent_rad=np.radians(120.0) keeps the 13 staves facing ahead.
ship.add_sensor(BowArray(shape="cylindrical", dome_radius_m=0.82, azimuth_extent_rad=2 * np.pi,
                         height_m=1.44, sensor_spacing_m=0.131, sensor_size_m=0.1,
                         freq_max_hz=5000.0, mounting_offset=StateVector([0.0, 0.0, -3.0])))
```

```{eval-rst}
.. automodule:: bluepebble.arrays
   :members:
```

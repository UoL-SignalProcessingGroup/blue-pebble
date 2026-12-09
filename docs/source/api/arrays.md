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

A towed array's cable and sensors follow the tow point's horizontal path. Each sensor is on the
path a fixed distance behind the tow point: the cable's horizontal reach for the first sensor, and
one sensor spacing more for each after it. Distances are measured along the path, so a change of
speed does not change the array's shape.

Through a turn the array bends to the shape of the track, and it comes onto the new course once
it has been towed through the turn. A 75 m array on 830 m of cable, after a 90° turn at 1°/s and
3.09 m/s, has its heading vary by more than 0.5° along its length for 112 s.

This is the "water pulley" solution of Gray, Anderson and Bitmead (1993), in which transverse
displacements move down the array at the tow speed with no damping. It assumes no drag or
tension, and holds for disturbances whose wavelengths are comparable to or longer than the
array. The cable runs straight in depth from the tow point to the array. `TowedArray.cable_nodes`
gives points along the cable, at most 10 m apart, for drawing it.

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

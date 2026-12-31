# odyseamulator-l2


Simulation tools for the ODYSEA winds and currents mission. For more information about ODYSEA, see: https://odysea.ucsd.edu/


This simulator enables statistical simulation of ODYSEA-like L2 observations of the surface currents. Its purpose is to generate efficiently realistic observations for science studies. The statistical noise is generated using look up tables provided by the development team

## ODYSEA
ODYSEA (Ocean DYnamics and Surface Exchange with the Atmosphere):  A revolutionary look at winds and surface currents

The ODYSEA satellite will bring into focus daily global surface currents and their interactions with winds to explore the Earth system and to improve weather and climate predictions.

## Installation

Installation is completed via pip. Clone this repository and navigate to odyseamulator-l2 before issuing:

>pip install .

## Run simulator

>odyseamul [parameter-file] --first\_cycle [integer] --last\_cycle [integer]

The parameter-file contains Information regarding the satellite configuration
(orbits, instrumental noise) and the OGCM model that will be used as an input.

A cycle is made of `NPASS` passes (`NPASS` is set in the configuration file).
Pass 0 is the first descending pass after `start_time`: even passes are
descending and odd passes are ascending. Cycles `first_cycle` to
`last_cycle - 1` are generated, and files are named
`[pattern_out]_c[cycle]_p[pass in the cycle].nc`. The `repeat_cycle` parameter
sets what a cycle is:

- `repeat_cycle = True` (default): repeat orbit. Every cycle replays the first
  `NPASS` passes of the orbit file, with the time shifted by
  `NSEC_CYCLE - DRIFT_CYCLE` seconds per cycle (configuration file). The ground
  track is the same in all cycles and the simulation can last longer than the
  orbit file.
- `repeat_cycle = False`: the orbit file is followed without repeating. Cycle
  `c` is made of the passes `c * NPASS` to `(c + 1) * NPASS - 1` of the orbit
  file, at their own time, so the ground track drifts as the orbit does.
  `NSEC_CYCLE` is not used. The simulation stops at `end_time` or at the end of
  the orbit file.

In both cases the model has to cover the time of the generated cycles and
`end_time` has to be after the last one.




## Dependencies

>numpy,
scipy,
xarray,
netCDF4,
dask,
pyyaml,
tqdm

They are installed by pip from `requirements.txt`. `pytest` is needed to run
the tests:

>pytest tests

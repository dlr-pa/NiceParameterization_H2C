# NiceParameterization_H2C

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24585314.svg)](https://doi.org/10.5281/zenodo.24585313)

## Description

Python implementation of a neural-network-based parameterization of ice crystal number for contrails of hydrogen-combustion aircraft.

Based on: Zink et al., 2026: "Contrail formation for aircraft with hydrogen combustion - Part 3: A neural-network-based parameterization of ice crystal number"

All references (equations, tables) refer to this publication.

The parameterization uses ambient conditions (temperature, pressure, humidity), ambient aerosol properties (number concentration, size, hygroscopicity) and aircraft-related parameters (overall efficiency of propulsion, core-exit radius, jet and aircraft speed, fuel consumption, number of engines) and returns the number of ice crystals formed per meter of flight path after the formation phase. The implementation reproduces the logic described in Appendix A of the manuscript.

Two scripts are provided:

- `NiceParameterization.py` - the parameterization implementation following the cookbook described in Appendix A of the manuscript.
- `ExampleUses.py` - illustrative example runs that exercise the parameterization across different scenarios. The purpose of each example is stated in inline comments.

The trained weights and scaling parameters are stored in the `WeightsAndScales/` directory, next to the code, with one subfolder per network (`ReducedNet/`, `FullNet/`, `ClassificationNet/`).

## Prerequisites

- Python 3
- NumPy

## Installation

Make sure the dependencies are installed. If not, run:

    pip install -r requirements.txt

This installs NumPy and pytest. pytest is only needed to run the tests.

### Running the tests

The tests in `tests/` verify the implementation and guard its outputs against unintended changes. From the repository root, run:

    python3 -m pytest tests

## Functions

- `NumberIceParticles_SingleAerosolPopulation`: one aerosol population.
- `NumberIceParticles_MultipleAerosolPopulations`: several aerosol populations, combined as a weighted mean.

Both return the number of ice crystals per meter of flight path for the whole aircraft. Both take the inputs described in the [Inputs](#inputs) section.

## Inputs

| Input | Unit | Shape |
|---|---|---|
| `Temp_amb` | K | `(nr_samples, 1)` |
| `pr_amb` | Pa | `(nr_samples, 1)` |
| `RHice_amb` | % | `(nr_samples, 1)` |
| `numberptc` | m^-3 | `(nr_samples, 1)`, or `(nr_samples, nr_populations)` for multiple populations |
| `hygrosc` | dimensionless | same as `numberptc` |
| `rad_dry` | m | same as `numberptc` |
| `radius_exit` | m | scalar or `(nr_samples, 1)` |
| `speed_jet_exit`, `speed_aircraft` | m s^-1 | scalar or `(nr_samples, 1)` |
| `fuel_consumption_tot` | kg m^-1 | scalar or `(nr_samples, 1)` |
| `effi` | dimensionless | scalar or `(nr_samples, 1)`, default 0.4 |
| `nr_engines` | - | scalar or `(nr_samples, 1)`, default 4 |

The propulsion inputs can be given in one of two modes, not both:

- **Geometry/speed mode:** `radius_exit`, `speed_jet_exit` and `speed_aircraft`.
- **Fuel-consumption mode:** `fuel_consumption_tot`, the total fuel consumption of the aircraft per flight meter.

The fuel-consumption mode is a first-order approximation (Eq. 22 of the manuscript): it estimates the engine size from the fuel consumption and sets the dilution scaling to unity. Both modes agree only for the reference engine of Table 1.

## Applicability

The neural networks are valid only within the parameter ranges of the training data (Table 1 of the manuscript). Outside these ranges the parameterization still computes a result, but `check_extrapolation` prints a warning. The checks refer to the neural networks, so they are applied internally to the values the networks receive: the pressure adjusted for the propulsion efficiency (Eq. 17) and the scaled total aerosol number concentration (Eq. 19, summed over all populations), not to the raw inputs. For this reason there is no separate check for the propulsion efficiency: it enters the networks only through the adjusted pressure, which is checked instead. The manuscript recommends clipping the inputs to these ranges.

| Input | Valid range |
|---|---|
| Ambient temperature `Temp_amb` | 210 K to 235 K |
| Ambient pressure `pr_amb` | 150 hPa to 400 hPa |
| Relative humidity over ice `RHice_amb` | 100 % to 140 % |
| Aerosol number concentration `numberptc` | 1 cm^-3 to 10 000 cm^-3 |
| Hygroscopicity `hygrosc` | 0.01 to 1.25 |
| Dry geometric mean radius `rad_dry` | 1 nm to 500 nm |

Which network is used depends on the conditions (flow chart in Appendix A of the manuscript):

- **FullNet:** applied across the full range of the training data.
- **ReducedNet:** applied for `Temp_amb` ≤ 225 K and 10 nm ≤ `rad_dry` ≤ 100 nm. It uses only ambient temperature, ambient pressure and aerosol number concentration.
- **ClassificationNet:** applied for 230 K ≤ `Temp_amb` ≤ 235 K. It decides whether ice crystals form at all.

## Usage

Run the examples in `ExampleUses.py` directly:

    python3 ExampleUses.py

The purpose of each example is given in the comments within that script.

To call the parameterization from your own code, use one of the two functions described in the Functions section above. All atmospheric inputs are arrays of shape `(nr_samples, 1)`, and the optional propulsion inputs may be scalars. For a single aerosol population, `numberptc`, `hygrosc` and `rad_dry` also have shape `(nr_samples, 1)`. For several populations, use `NumberIceParticles_MultipleAerosolPopulations` and pass these three inputs with shape `(nr_samples, nr_populations)`. The example below shows both calls:

    import numpy as np
    from NiceParameterization import (NumberIceParticles_SingleAerosolPopulation,
                                      NumberIceParticles_MultipleAerosolPopulations)

    # three flight levels (nr_samples = 3), all arrays of shape (nr_samples, 1)
    Temp_amb = np.array([[225.0], [221.0], [216.0]])        # K
    pr_amb = np.array([[25000.0], [22000.0], [19000.0]])    # Pa
    RHice_amb = np.full((3, 1), 120.0)                      # %

    # single aerosol population
    Y = NumberIceParticles_SingleAerosolPopulation(
        Temp_amb, pr_amb, RHice_amb,
        numberptc=np.full((3, 1), 600e6),                   # m^-3
        hygrosc=np.full((3, 1), 0.5),                       # -
        rad_dry=np.full((3, 1), 15e-9),                     # m
        radius_exit=0.5, speed_jet_exit=230.0, speed_aircraft=250.0,
        effi=0.4, nr_engines=4)
    print(Y)  # ice crystals per meter of flight path, whole aircraft

    # two aerosol populations (shape (nr_samples, nr_populations))
    Y_multi = NumberIceParticles_MultipleAerosolPopulations(
        Temp_amb, pr_amb, RHice_amb,
        numberptc=np.array([[400e6, 200e6]] * 3),           # m^-3
        hygrosc=np.array([[0.05, 0.8]] * 3),                # -
        rad_dry=np.array([[5e-9, 50e-9]] * 3),              # m
        radius_exit=0.5, speed_jet_exit=230.0, speed_aircraft=250.0,
        effi=0.4, nr_engines=4)
    print(Y_multi)

## License

The source code is licensed under Apache 2.0 (see LICENSE file on top level). The data is licensed under CC-BY-4.0 (see LICENSE file in the subfolder WeightsAndScales).

## Support

For questions or issues, please contact the corresponding author (josef.zink@dlr.de).

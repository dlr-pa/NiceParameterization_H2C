# NiceParameterization_H2C

## Description

Python implementation of the neural-network-based parameterization of ice crystal number for contrails of hydrogen-combustion aircraft.

Based on: Zink et al., 2026: "Contrail formation for aircraft with hydrogen combustion - Part 3: A neural-network-based parameterization of ice crystal number"

The parameterization uses ambient conditions (temperature, pressure, humidity), ambient aerosol properties (number concentration, size, hygroscopicity) and aircraft-related parameters (overall efficiency of propulsion, core-exit radius, jet and aircraft speed, fuel consumption, number of engines) and returns the number of ice crystals formed per meter of flight path. The implementation reproduces the logic described in Appendix A of the manuscript.

Two scripts are provided:

- `NiceParameterization.py` - the parameterization implementation following the cookbook described in Appendix A of the manuscript.
- `ExampleUses.py` - illustrative example runs that exercise the parameterization across different scenarios. The purpose of each example is stated in inline comments.

The trained weights and scaling parameters are stored in the `WeightsAndScales/` directory, next to the code, with one subfolder per network:

- `ReducedNet/` - reduced network (three inputs)
- `FullNet/` - full network (six inputs)
- `ClassificationNet/` - classification network (six inputs, no hybrid-coordinate scale parameters)

## Prerequisites

- Python 3
- NumPy (see `requirements.txt`)

## Installation

Install the dependencies with pip:

    pip install -r requirements.txt

Or, with `uv`:

    uv pip install -r requirements.txt

## Usage

Run the examples in `ExampleUses.py` directly:

    python ExampleUses.py

Each example prints its results and checks them against the documented values; the script stops with an error if a result differs by more than 1 %. The purpose of each example is given in the comments within that script.

## License

## Support

For questions or issues, please contact the corresponding author (josef.zink@dlr.de).
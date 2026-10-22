# NiceParameterization_H2C

## Description

Python implementation of the neural-network-based parameterization of ice crystal number for contrails of hydrogen-combustion aircraft.

Based on: Zink et al., 2026: "Contrail formation for aircraft with hydrogen combustion - Part 3: A neural-network-based parameterization of ice crystal number"

The parameterization uses ambient conditions (temperature, pressure, humidity), ambient aerosol properties (number concentration, size, hygroscopicity) and aircraft-related parameters (overall efficiency of propulsion, core-exit radius, jet and aircraft speed, fuel consumption, number of engines) and returns the number of ice crystals formed per meter of flight path. The implementation reproduces the logic described in Appendix A of the manuscript.

Two scripts are provided:

- `NiceParameterization.py` - the parameterization implementation following the cookbook described in Appendix A of the manuscript.
- `ExampleUses.py` - illustrative example runs that exercise the parameterization across different scenarios. The purpose of each example is stated in inline comments.

The trained weights and scaling parameters used by the networks are stored in the `WeightsAndScales/` directory, next to the code.

## Prerequisites

- Python 3
- NumPy

## Usage

Run the examples in `ExampleUses.py` directly:

    python ExampleUses.py

The purpose of each example and its expected output are given in the comments within that script.

## License

## Support

For questions or issues, please contact the corresponding author (josef.zink@dlr.de).
"""
Illustrative example uses for the contrail ice crystal number parameterization
of hydrogen-combustion aircraft (Zink et al., 2026, Part 3). Run directly to
print each example's results and check them against the documented values.
"""

import numpy as np
from NiceParameterization import (NumberIceParticles_SingleAerosolPopulation,
                                  NumberIceParticles_MultipleAerosolPopulations)


def check_against_documented(label, result, expected):
    """
    Assert that the computed values match the expected values of an example.
    The expected values are this code's results with five significant figures.
    They are regression values of this implementation, and serve to detect unintended changes.
    The relative tolerance is 1e-4 (0.01 %).
    """
    np.testing.assert_allclose(np.ravel(result), expected, rtol=1e-4, atol=0, err_msg=label)

# -----------------------------------------------------------------------------
# Common setup: four standard-atmosphere (ISA) conditions at different
# flight levels. They were chosen so that every decision branch of the
# flow chart (Fig. A1) is exercised:
#   234.85 K  -> ClassificationNet is called (230 K <= Temp_amb <= 235 K)
#   229.65 K  -> only FullNet is applied (Temp_amb > 225 K)
#   221.85 K  -> ReducedNet can be applied as alternative (Temp_amb <= 225 K AND 10 nm <= rd <= 100 nm)
#   216.65 K  -> ReducedNet can be applied as alternative (Temp_amb <= 225 K AND 10 nm <= rd <= 100 nm)
# -----------------------------------------------------------------------------

# Default inputs shared by the examples below. Example 5 overrides
# numberptc, hygrosc and rad_dry with its own multi-population values.
# shape: (nr_samples, 1)
Temp_amb = np.array([234.85, 229.65, 221.85, 216.65]).reshape(-1, 1) # K, ambient temperature
pr_amb = np.array([34581, 30742, 25636, 22632]).reshape(-1, 1) # Pa, ambient pressure
RHice_amb = 120 * np.ones_like(Temp_amb) # %, ambient relative humidity

# single aerosol population
# same value for all four samples (different values for each sample
#   would be of course also possible)
numberptc = 600e6 * np.ones_like(Temp_amb) # m^-3, aerosol number concentration
hygrosc = 0.5  * np.ones_like(Temp_amb) # dimensionless, hygroscopicity
rad_dry = 15e-9 * np.ones_like(Temp_amb) # m, geometric mean dry radius

# reference engine (Table 1)
effi = 0.4 # dimensionless, overall efficiency of propulsion
radius_exit = 0.5 # m, engine core exit radius
speed_jet_exit = 230 * np.ones_like(Temp_amb) # m s^-1, core exit excess jet speed
speed_aircraft = 250 * np.ones_like(Temp_amb) # m s^-1, aircraft speed

nr_engines = 4 # number of engines

# =============================================================================
# EXAMPLE 1 — Reference engine, geometry/speed input mode, only FullNet
# =============================================================================
# Purpose: baseline call with the reference engine of Table 1 (radius_exit = 0.5 m,
#   speed_jet_exit = 230 m/s, speed_aircraft = 250 m/s). These are the reference
#   values, so all scaling factors are 1 and the result is the reference result.
Nice_reference_geom = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 1 (reference engine, geometry/speed mode, only FullNet):",
      [f"{v:.2e}" for v in Nice_reference_geom.flatten()])
check_against_documented("Example 1", Nice_reference_geom, [0.0, 3.4363e+11, 5.0546e+11, 6.9361e+11])


# =============================================================================
# EXAMPLE 2 — Reference engine, fuel-consumption input mode (same conditions)
# =============================================================================
# Purpose: show that the two allowed input modes give the same result for
#   the reference engine, which is described here by its total fuel consumption
#   instead of its geometry. The fuel-consumption values were derived from Eq.(10)
#   in Bier et al. (2024) so they match the reference geometry exactly.
fuel_consumption_tot = (
    np.array([0.00153177, 0.00138224, 0.00117832, 0.00105535])
    .reshape((-1, 1)) * nr_engines) # kg m^-1, fuel consumption of whole aircraft 
Nice_reference_fuel = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=None, speed_jet_exit=None, speed_aircraft=None,
    fuel_consumption_tot=fuel_consumption_tot,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 2 (reference engine, fuel-consumption mode, only FullNet):",
      [f"{v:.2e}" for v in Nice_reference_fuel.flatten()])
check_against_documented("Example 2", Nice_reference_fuel, [0.0, 3.4363e+11, 5.0546e+11, 6.9361e+11])


# =============================================================================
# EXAMPLE 3 — ReducedNet instead of FullNet (same conditions)
# =============================================================================
# Purpose: demonstrate the effect of choosing the reduced network. The
#   ReducedNet uses only three inputs (ambient temperature, pressure, aerosol
#   number concentration) and is only valid for
#   Temp_amb <= 225 K and 10 nm <= rd <= 100 nm (Appendix A, Fig. A1).
#   For the two low temperatures (221.85 K, 216.65 K) it is used.
Nice_reduced_net = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=True)
print("Example 3 (reference engine, ReducedNet instead of FullNet):",
      [f"{v:.2e}" for v in Nice_reduced_net.flatten()])
# Differs from Examples 1 and 2 because FullNet and ReducedNet have different
# fitting errors.
check_against_documented("Example 3", Nice_reduced_net, [0.0, 3.4363e+11, 5.1075e+11, 7.3435e+11])


# =============================================================================
# EXAMPLE 4a — Smaller engine, fuel-consumption mode (pure linear scaling)
# =============================================================================
# Purpose: model a smaller engine by assuming half the core-exit radius
#   (-> exit area/4) and correspondingly dividing the total fuel consumption
#   by 4. In fuel-consumption mode the dilution scaling s_dil is set to unity. 
#   Only the geometric factor s_E_hat^2 is set to 1/4 (Eq. 22), and the ice crystal 
#   number scales by this factor.
fuel_consumption_tot_smallengine = fuel_consumption_tot / 4
Nice_small_engine_fuel = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=None, speed_jet_exit=None, speed_aircraft=None,
    fuel_consumption_tot=fuel_consumption_tot_smallengine,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 4a (small engine, fuel-consumption mode):",
      [f"{v:.2e}" for v in Nice_small_engine_fuel.flatten()])
check_against_documented("Example 4a", Nice_small_engine_fuel, [0.0, 8.5908e+10, 1.2636e+11, 1.7340e+11])


# =============================================================================
# EXAMPLE 4b — Smaller engine, geometry/speed input mode (advanced dilution scaling)
# =============================================================================
# Purpose: halve the core-exit radius and use the geometry/speed input mode. 
#   Now the advanced dilution scaling (Eq. 19) is applied.
#   The scaling is non-linear, so the result is NOT simply Nice_ref/4.
#   Smaller engine produces relatively MORE ice crystals than the
#   linear scaling would predict.
radius_exit_smallengine = radius_exit / 2
Nice_small_engine_geom = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit_smallengine, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 4b (small engine, geometry/speed mode):",
      [f"{v:.2e}" for v in Nice_small_engine_geom.flatten()])
check_against_documented("Example 4b", Nice_small_engine_geom, [0.0, 1.1817e+11, 2.0070e+11, 2.9368e+11])


# =============================================================================
# EXAMPLE 5 — Multiple aerosol populations (Eq. 16, weighted mean)
# =============================================================================
# Purpose: demonstrate the multi-population path.
#   Use three populations per sample, each differing in number concentration,
#   hygroscopicity and geometric mean dry radius.

# shape (nr_samples, nr_populations) = (4, 3)
# np.tile(...) repeats the same three populations for each row.
nr_samples = Temp_amb.shape[0]
numberptc = np.tile([300e6, 200e6, 100e6], (nr_samples, 1)) 
hygrosc   = np.tile([0.05, 0.5, 1],   (nr_samples, 1))
rad_dry   = np.tile(np.array([2e-9, 20e-9, 200e-9]), (nr_samples, 1))
Nice_multi_population = NumberIceParticles_MultipleAerosolPopulations(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 5 (three populations):",
      [f"{v:.2e}" for v in Nice_multi_population.flatten()])
check_against_documented("Example 5", Nice_multi_population, [0.0, 2.1458e+11, 4.1431e+11, 5.9368e+11])
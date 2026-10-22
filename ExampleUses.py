"""
Illustrative example uses for the contrail ice crystal number parameterization
of hydrogen-combustion aircraft (Zink et al., 2026, Part 3). Run directly to
print each example's results; expected output is shown in comments for reference.
"""

import numpy as np
from NiceParameterization import (NumberIceParticles_SingleAerosolPopulation,
                                  NumberIceParticles_MultipleAerosolPopulations)

# -----------------------------------------------------------------------------
# Common setup: four standard‑atmosphere (ISA) conditions at different
# flight levels. They were chosen so that every decision branch of the
# flow chart (Fig. A1) is exercised:
#   234.85 K  -> ClassificationNet is called (230 K < Ta <= 235 K)
#   229.65 K  -> only FullNet is applied (Ta > 225 K)
#   221.85 K  -> ReducedNet can be applied as alternative (Ta <= 225 K AND 10 nm <= rd <= 100 nm)
#   216.65 K  -> ReducedNet can be applied as alternative (Ta <= 225 K AND 10 nm <= rd <= 100 nm)
# -----------------------------------------------------------------------------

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
# Purpose: baseline call with the reference engine of Table 1, where no
#   scaling is required (the geometry matches the reference values exactly).
Nice_reference_geom = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=False)
print("Example 1 (reference engine, geometry/speed mode, only FullNet):",
      [f"{v:.2e}" for v in Nice_reference_geom.flatten()])
# Output: 
# ['0.00e+00', '3.44e+11', '5.05e+11', '6.94e+11'] # m^-1


# =============================================================================
# EXAMPLE 2 — Reference engine, fuel‑consumption input mode (same conditions)
# =============================================================================
# Purpose: show that the two allowed input modes give the same result for
#   the reference engine. The fuel‑consumption values were derived from Eq.(10)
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
# Output (same as in Example 1): 
# ['0.00e+00', '3.44e+11', '5.05e+11', '6.94e+11'] 


# =============================================================================
# EXAMPLE 3 — ReducedNet instead of FullNet (same conditions)
# =============================================================================
# Purpose: demonstrate the effect of choosing the reduced network. The
#   ReducedNet uses only three inputs (ambient temperature, pressure, aerosol
#   number concentration) and is only valid for
#   Ta <= 225 K and 10 nm <= rd <= 100 nm (Appendix A, Fig. A1).
#   For the two low temperatures (221.85 K, 216.65 K) it is used.
Nice_reduced_net = NumberIceParticles_SingleAerosolPopulation(
    Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
    radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
    speed_aircraft=speed_aircraft, fuel_consumption_tot=None,
    effi=effi, nr_engines=nr_engines, use_redNetwork=True)
print("Example 3 (reference engine, ReducedNet instead of FullNet):",
      [f"{v:.2e}" for v in Nice_reduced_net.flatten()])
# Output (differs from Example 1 and 2 due to different fitting errors of FullNet
# and ReducedNet):
# ['0.00e+00', '3.44e+11', '5.11e+11', '7.34e+11']    


# =============================================================================
# EXAMPLE 4a — Smaller engine, fuel‑consumption mode (pure linear scaling)
# =============================================================================
# Purpose: model a smaller engine by assuming half the core‑exit radius
#   (-> exit area/4) and correspondingly dividing the total fuel consumption
#   by 4. In fuel‑consumption mode the dilution scaling s_dil is set to unity. 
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
# Output:
# ['0.00e+00', '8.59e+10', '1.26e+11', '1.73e+11']


# =============================================================================
# EXAMPLE 4b — Smaller engine, geometry/speed input mode (advanced dilution scaling)
# =============================================================================
# Purpose: halve the core‑exit radius and use the geometry/speed input mode. 
#   Now the advanced dilution scaling (Eq. 19) is applied.
#   The scaling is non‑linear, so the result is NOT simply Nice_ref/4.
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
# Output: 
# ['0.00e+00', '1.18e+11', '2.01e+11', '2.94e+11']


# =============================================================================
# EXAMPLE 5 — Multiple aerosol populations (Eq. 16, weighted mean)
# =============================================================================
# Purpose: demonstrate the multi‑population path.
#   Use three populations per sample, each differing in number concentration,
#   hygroscopicity and geometric mean dry radius.s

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
# Output:
# ['0.00e+00', '2.15e+11', '4.14e+11', '5.94e+11']
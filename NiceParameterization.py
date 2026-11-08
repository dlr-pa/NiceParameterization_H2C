"""
Python implementation of the neural-network-based parameterization of
ice crystal number for contrails of hydrogen-combustion aircraft.

Based on:
  Zink et al., 2026: "Contrail formation for aircraft with
  hydrogen combustion - Part 3: A neural-network-based parameterization of
  ice crystal number" 
"""
import os
import numpy as np

def read_weights(filepath):
    """
    Load weight matrices + biases of a network.
    :param filepath: full path to file named weights_[...]_[...].dat
    :type filepath: str
    :return: weight matrix and bias vector
    :rtype: tuple(np.ndarray, np.ndarray)
    """
    with open(filepath) as f:
        lines = f.readlines()
        # read the first line, which gives information about the matrix shape
        m, n = (int(x) for x in lines[0].strip().split(' '))
        weights = np.zeros((m,n))
        bias = np.zeros((1,n))
        
        # read in data line by line
        for i in np.arange(1, len(lines)-1):
            weights[i-1,:] = [float(x) for x in lines[i].strip().split(' ')]
            
        # last line are the biases
        bias[0,:] = [float(x) for x in lines[-1].strip().split(' ')]
        
    return weights, bias

def read_scales(filepath):
    """
    Load the standardization scales (means and standard deviations of 
                                     training data).
    :param filepath: full path to file named scales_[...]_[...].dat
    :type filepath: str
    :return: tuple of (mean, standard-deviation arrays)
    :rtype: tuple(np.ndarray, np.ndarray)
    """
    with open(filepath) as f:
        lines = f.readlines()
        # read the first line, which gives information about the array shape
        m = int(lines[0].strip())
        mean = np.zeros((1, m))
        std = np.zeros((1,m))
        
        # second line are the means
        mean[0,:] = [float(x) for x in lines[1].strip().split(' ')]
        # third line the standard deviations
        std[0,:] = [float(x) for x in lines[2].strip().split(' ')]
        
    return mean, std

def read_scaleParams(filepath):
    """
    Read the scale parameters for the hybrid-coordinate transformation of the 
    output data.
    :param filepath: full path to file named scaleParams_[...]_[...].dat
    :type filepath: str
    :return: tuple of (Y_crit, alpha)
    :rtype: tuple(float, float)
    """
    with open(filepath) as f:
        lines = f.readlines()
        Y_crit = float(lines[0].strip())
        alpha = float(lines[1].strip())
        
    return Y_crit, alpha 

def logistic_function(x, x0=0, alpha=1):
    """
    Logistic sigmoid function (Eq. 5). Steepness is controlled by alpha (Fig. 3a).
    :param x: input value(s)
    :type x: np.ndarray or float
    :param x0: center of the sigmoid (defaults to 0)
    :type x0: float
    :param alpha: steepness parameter (defaults to 1)
    :type alpha: float
    :return: sigmoid output
    :rtype: np.ndarray or float
    """
    return 1/(1+np.exp(-alpha*(x-x0)))

def HybridCoordinates_ref(Y_crit=1e10, alpha=5):
    """
    Build the reference vectors for the hybrid output data transformation.
    Below a critical value Y_crit a logarithmic and above a linear transformation is used.
    A sigmoidal transition between the two regimes is controlled by the parameter alpha.
    This function calculates a reference and a transformed reference.
    Transformations and inverse transformations are later done via interpolation.
    -> Eqs. (5) and (6)
    :param Y_crit: critical value separating the logarithmic and linear regime (defaults to 1e10)
    :type Y_crit: float
    :param alpha: steepness of the sigmoidal transition (defaults to 5)
    :type alpha: float
    :return: tuple of (Y_ref, Y_trans_ref)
    :rtype: tuple(np.ndarray, np.ndarray)
    """
    
    Y_ref = np.concatenate((np.zeros(1), np.logspace(0, 13, 10000)))
    
    # scale the reference vector; before add one to avoid problems with zero when taking the logarithm
    Y_ref_scaled = (Y_ref+1)/Y_crit 
    
    sigmoid = logistic_function(Y_ref_scaled, x0=1, alpha=alpha)
    
    # ensure steady and differentiable transition for alpha-->infinity:
    # the linear branch a*Y_scaled + b is chosen so that it equals log10(Y_scaled)
    # (value and slope) at Y_scaled = 1, i.e. at the transition point
    a = 1/np.log(10)
    b = -a
    
    Y_trans_ref = sigmoid*(a*Y_ref_scaled + b) + (1-sigmoid)*np.log10(Y_ref_scaled)
    
    return Y_ref, Y_trans_ref


# Loading all network parameters and reference vectors (module level)
# Paths are resolved relative to this file, so the module works from any working directory.
path_ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'WeightsAndScales') + os.sep

# ReducedNet 
weights_HL_redParams, bias_HL_redParams = read_weights(path_ref + 'ReducedNet/weights_HiddenLayer_redParams.dat')
weights_OL_redParams, bias_OL_redParams = read_weights(path_ref + 'ReducedNet/weights_OutputLayer_redParams.dat')
mean_input_redParams, std_input_redParams = read_scales(path_ref + 'ReducedNet/scales_Input_redParams.dat')
Y_crit_redParams, alpha_redParams = read_scaleParams(path_ref + 'ReducedNet/scaleParams_redParams.dat')
Y_ref_redParams, Y_trans_ref_redParams = HybridCoordinates_ref(Y_crit=Y_crit_redParams, alpha=alpha_redParams)

# FullNet
weights_HL_allParams, bias_HL_allParams = read_weights(path_ref + 'FullNet/weights_HiddenLayer_allParams.dat')
weights_OL_allParams, bias_OL_allParams = read_weights(path_ref + 'FullNet/weights_OutputLayer_allParams.dat')
mean_input_allParams, std_input_allParams = read_scales(path_ref + 'FullNet/scales_Input_allParams.dat')
Y_crit_allParams, alpha_allParams = read_scaleParams(path_ref + 'FullNet/scaleParams_allParams.dat')
Y_ref_allParams, Y_trans_ref_allParams = HybridCoordinates_ref(Y_crit=Y_crit_allParams, alpha=alpha_allParams)

# ClassificationNet
weights_HL_classification, bias_HL_classification = read_weights(path_ref + 'ClassificationNet/weights_HiddenLayer_classification.dat')
weights_OL_classification, bias_OL_classification = read_weights(path_ref + 'ClassificationNet/weights_OutputLayer_classification.dat')
mean_input_classification, std_input_classification = read_scales(path_ref + 'ClassificationNet/scales_Input_classification.dat')


def NumberIceParticles_BASE(X):
    """
    Helper for function NumberIceParticles_SingleAerosolPopulation().
    Here the actual reconstruction of the neural network is done.
    We differ between the neural network with reduced and the one with all parameters.
    Implements Eqs. (2a)-(2d) and applies the inverse of the hybrid-coordinate 
    transformation (Eqs. 5-6).
    :param X: input matrix (nr_samples, n_inputs)
    :type X: np.ndarray
    :return: number of formed ice particles
    :rtype: np.ndarray of shape (nr_samples, 1)
    """
    
    # work on a copy so the caller's array is not modified by the log-scaling below
    X = np.array(X, dtype=np.float64, copy=True)

    # ReducedNet
    if X.shape[1]==weights_HL_redParams.shape[0]:
        weights_HL = weights_HL_redParams
        bias_HL = bias_HL_redParams
        weights_OL = weights_OL_redParams
        bias_OL = bias_OL_redParams
        
        mean_input = mean_input_redParams
        std_input = std_input_redParams
        
        Y_ref = Y_ref_redParams
        Y_trans_ref = Y_trans_ref_redParams
        
        # logscaling (Eq. 3) of variables with large spans
        X[:, 2] = np.log10(X[:, 2])  # numberptc
    
    # FullNet
    elif X.shape[1]==weights_HL_allParams.shape[0]:
        weights_HL = weights_HL_allParams
        bias_HL = bias_HL_allParams
        weights_OL = weights_OL_allParams
        bias_OL = bias_OL_allParams
        
        mean_input = mean_input_allParams 
        std_input = std_input_allParams
        
        Y_ref = Y_ref_allParams
        Y_trans_ref = Y_trans_ref_allParams
        
        # logscaling (Eq. 3) of variables with large spans
        X[:, 3] = np.log10(X[:, 3])  # numberptc
        X[:, 4] = np.log10(X[:, 4])  # hygrosc
        X[:, 5] = np.log10(X[:, 5])  # rad_dry
            
    else:
        raise ValueError('Wrong shape of input matrix X')
        
    # standardize the input values (Eq. 4)
    x = (X-mean_input)/std_input 

    # prediction
    # linear combination of input parameters (Eq. 2a)
    nodes = x.dot(weights_HL) + bias_HL

    # Relu activation (Eqs. 2b, 7)
    nodes_activated = np.maximum(0, nodes)
    
    # calculation of network output (Eqs. 2c, 2d)
    output = nodes_activated.dot(weights_OL) + bias_OL

    # do the inverse of the hybrid transformation (Eqs. 5, 6), use interpolation
    Y = np.interp(output.flatten(), Y_trans_ref, Y_ref)
    Y = np.reshape(Y, (-1,1))
    
    return Y

def Classification(X):
    '''
    For temperatures from 230 K to 235 K we use a binary classification network to predict if
    ice crystals form (class 1) or not (class 0).
    :param X: input matrix (nr_samples, n_inputs)
    :type X: np.ndarray
    :return: binary indicator (1 if ice crystals form, 0 otherwise)
    :rtype: np.ndarray of shape (nr_samples, 1)
    '''

    if X.shape[1]!=weights_HL_classification.shape[0]:
        raise ValueError('Wrong shape of input matrix X')
    
    weights_HL = weights_HL_classification
    bias_HL = bias_HL_classification
    weights_OL = weights_OL_classification
    bias_OL = bias_OL_classification
    
    mean_input = mean_input_classification
    std_input = std_input_classification
    
    # work on a copy so the caller's array is not modified by the log-scaling below
    X = np.array(X, dtype=np.float64, copy=True)

    # logscaling (Eq. 3)
    X[:, 3] = np.log10(X[:, 3])  # numberptc
    X[:, 4] = np.log10(X[:, 4])  # hygrosc
    X[:, 5] = np.log10(X[:, 5])  # rad_dry
      
    # standardize the input values (Eq. 4)
    x = (X-mean_input)/std_input 

    # linear combination of input parameters (Eq. 2a)
    nodes = x.dot(weights_HL) + bias_HL

    # Relu activation (Eqs. 2b, 7)
    nodes_activated = np.maximum(0, nodes)
    
    # calculation of network output (Eqs. 2c)
    output = nodes_activated.dot(weights_OL) + bias_OL
    
    # transform probabilistic output into binary classification (Eq. 13)
    # Because sigma(y) >= 0.5 holds exactly when y >= 0, we can threshold the pre-activation
    # a' directly at 0 instead of applying the sigmoid then comparing to 0.5.
    # Equivalent to Eq. 13, and numerically more robust.
    Y = np.where(output<0, 0, 1)
    Y = np.reshape(Y, (-1,1))
    
    return Y


def check_extrapolation(Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry):
    """
    Check for extrapolation. Warns if an input variable lies outside the validity range of the trained networks.
    Called internally with the values the networks receive: the pressure adjusted for the propulsion
    efficiency (Eq. 17) and the scaled total aerosol number concentration (Eq. 19). No separate check
    for efficiency is needed, as it enters the networks only through the adjusted pressure.
    Only the lower temperature limit is checked; ambient temperatures above 235 K give zero ice crystals.
    """
    
    # Flatten the input arrays to ensure they have shape (nr_samples,)
    Temp_amb = Temp_amb.flatten()
    pr_amb = pr_amb.flatten()
    RHice_amb = RHice_amb.flatten()
    numberptc = numberptc.flatten()
    hygrosc = hygrosc.flatten()
    rad_dry = rad_dry.flatten()
    
    # Check temperature values
    lowerlim_Temp_amb = 210
    temp_extrap_indices = np.where(Temp_amb < lowerlim_Temp_amb)[0]
    if temp_extrap_indices.size > 0:
        print(f"Extrapolation in 'Temp_amb' at sample indices: {temp_extrap_indices}")
    
    # Pressure values
    lowerlim_pr_amb = 150e2
    upperlim_pr_amb = 400e2
    pr_extrap_indices = np.where((pr_amb < lowerlim_pr_amb) | (pr_amb > upperlim_pr_amb))[0]
    if pr_extrap_indices.size > 0:
        print(f"Extrapolation in 'pr_amb' at sample indices: {pr_extrap_indices}")
    
    # Relative humidity values
    lowerlim_RHice_amb = 100
    upperlim_RHice_amb = 140
    RH_extrap_indices = np.where((RHice_amb < lowerlim_RHice_amb) | (RHice_amb > upperlim_RHice_amb))[0]
    if RH_extrap_indices.size > 0:
        print(f"Extrapolation in 'RHice_amb' at sample indices: {RH_extrap_indices}")
        
    # Number concentration values
    lowerlim_numberptc = 1e6
    upperlim_numberptc = 1e10
    numberptc_extrap_indices = np.where((numberptc < lowerlim_numberptc) | (numberptc > upperlim_numberptc))[0]
    if numberptc_extrap_indices.size > 0:
        print(f"Extrapolation in 'numberptc' at sample indices: {numberptc_extrap_indices}")
    
    # Hygroscopicity parameter values
    lowerlim_hygrosc = 0.01
    upperlim_hygrosc = 1.25
    hygrosc_extrap_indices = np.where((hygrosc < lowerlim_hygrosc) | (hygrosc > upperlim_hygrosc))[0]
    if hygrosc_extrap_indices.size > 0:
        print(f"Extrapolation in 'hygrosc' at sample indices: {hygrosc_extrap_indices}")
    
    # Dry particle radius values
    lowerlim_rad_dry = 1e-9  
    upperlim_rad_dry = 500e-9  
    rad_dry_extrap_indices = np.where((rad_dry < lowerlim_rad_dry) | (rad_dry > upperlim_rad_dry))[0]
    if rad_dry_extrap_indices.size > 0:
        print(f"Extrapolation in 'rad_dry' at sample indices: {rad_dry_extrap_indices}")
    



def _check_optional_input_shape(name, value, nr_samples):
    """
    Raise ValueError if an optional input is neither a scalar nor of shape (nr_samples, 1).
    Without this check a wrongly shaped array could broadcast silently into the result.
    """
    if value is None:
        return
    shape = np.shape(value)
    if shape != () and shape != (nr_samples, 1):
        raise ValueError(
            f"'{name}' must be a scalar or have shape ({nr_samples}, 1), got {shape}."
        )


def NumberIceParticles_SingleAerosolPopulation(Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
                                               radius_exit=None, speed_jet_exit=None, speed_aircraft=None,
                                               fuel_consumption_tot=None, effi=0.4, nr_engines=4,
                                               use_redNetwork=True):
    '''
    Number of formed ice particles for a single aerosol population.
    All inputs must have shape (nr_samples, 1).
    
    Exactly one input mode must be used:
    1. Geometry/speed mode:
       - radius_exit
       - speed_jet_exit
       - speed_aircraft
    2. Fuel-consumption mode:
       - fuel_consumption_tot
    Do not provide both modes at the same time.
    
    :param Temp_amb: ambient temperature / K
    :type Temp_amb: np.array of shape (nr_samples, 1)
    
    :param pr_amb: ambient pressure / Pa
    :type pr_amb: np.array of shape (nr_samples, 1)
    
    :param RHice_amb: ambient relative humidity over ice / %
    :type RHice_amb: np.array of shape (nr_samples, 1)
    
    :param numberptc: number concentration of aerosol population / m^-3
    :type numberptc: np.array of shape (nr_samples, 1)
    
    :param hygrosc: hygroscopicity of aerosol population / -
    :type hygrosc: np.array of shape (nr_samples, 1)
    
    :param rad_dry: mean dry radius of aerosol population / m
    :type rad_dry: np.array of shape (nr_samples, 1)
    
    :param radius_exit: engine core exit radius / m
    :type radius_exit: float or np.array of shape (nr_samples, 1), optional

    :param speed_jet_exit: jet exit speed / m s^-1
    :type speed_jet_exit: float or np.array of shape (nr_samples, 1), optional

    :param speed_aircraft: aircraft speed / m s^-1
    :type speed_aircraft: float or np.array of shape (nr_samples, 1), optional
    
    :param fuel_consumption_tot: total fuel consumption of aircraft per flight meter / kg m^-1
    :type fuel_consumption_tot: float or  np.array of shape (nr_samples, 1) 
    
    :param effi: overall propulsion efficiency, defaults to 0.4
    :type effi: float or  np.array of shape (nr_samples, 1), optional
    
    :param nr_engines: number of engines, defaults to 4
    :type nr_engines: int or  np.array of shape (nr_samples, 1), optional

    :param use_redNetwork: use reduced neural network model, defaults to True
    :type use_redNetwork: bool, optional
    
    :return: number of formed ice particles per flight meter for whole aircraft / m^-1
    :rtype: np.array of shape (nr_samples, 1)
    '''
    
    # input validation: exactly one input mode
    geom_inputs = (radius_exit, speed_jet_exit, speed_aircraft)
    geom_all_given = all(v is not None for v in geom_inputs)
    geom_any_given = any(v is not None for v in geom_inputs)
    fuel_given = fuel_consumption_tot is not None
    
    if fuel_given and geom_any_given:
        raise ValueError(
            "Provide either fuel_consumption_tot OR "
            "(radius_exit, speed_jet_exit, speed_aircraft), not both."
        )
    
    if not fuel_given and not geom_any_given:
        raise ValueError(
            "Missing propulsion input. Provide either fuel_consumption_tot OR "
            "all of (radius_exit, speed_jet_exit, speed_aircraft)."
        )
    
    if geom_any_given and not geom_all_given:
        raise ValueError(
            "Incomplete geometry/speed input. Provide all of "
            "(radius_exit, speed_jet_exit, speed_aircraft)."
        )
    
    # shape check for optional inputs that may be scalars or per-sample arrays
    nr_samples = np.shape(Temp_amb)[0]
    for name, value in (("radius_exit", radius_exit), ("speed_jet_exit", speed_jet_exit),
                        ("speed_aircraft", speed_aircraft),
                        ("fuel_consumption_tot", fuel_consumption_tot),
                        ("effi", effi), ("nr_engines", nr_engines)):
        _check_optional_input_shape(name, value, nr_samples)

    # switches for the sub-region definitions (Appendix A, Fig. A1) 
    homFreezingTemp_upperLim = 235        # K, above 235 K no ice crystals form
    switch_rad_dry_lowerLim = 10e-9       # m, 10 nm (lower limit ReducedNet)
    switch_rad_dry_upperLim = 100e-9      # m, 100 nm (upper limit ReducedNet)
    switch_Temp_amb = 225                 # K, switch between reduced and full net
    switch_Temp_amb_classification = 230  # K, for classification net application
    
    # reference values (Table 1)
    effi_ref = 0.4                           # dimensionless
    speed_jet_exit_ref = 230                 # m s^-1
    speed_aircraft_ref = 250                 # m s^-1
    speed_tot_exit_ref =  speed_jet_exit_ref +  speed_aircraft_ref
    radius_exit_ref = 0.5                    # m
  
    # scaling factors
    if fuel_given:
        # reference fuel consumption after Eq.(10) in Bier et al. (2024)
        Texit_ref = 580                      # K
        heat = 120e6                         # J kg^-1, heat of combustion
        heatcap_cp_dryair = 1.020e3          # J kg^-1 K^-1
        const_gas_dryair = 287               # J kg^-1 K^-1

        constant = (
            np.pi * radius_exit_ref**2 / const_gas_dryair / Texit_ref
            * speed_tot_exit_ref / speed_aircraft_ref
            / (heat * (1 - effi_ref) / heatcap_cp_dryair)
        )
        
        # reference fuel consumption (already per engine)
        fuel_consumption_ref = constant * (Texit_ref - Temp_amb) * pr_amb

        # actual fuel consumption per engine!
        fuel_consumption = fuel_consumption_tot/nr_engines

        # approximate scaling (Eq. 22)
        s_E_hat = np.sqrt(fuel_consumption * effi / (fuel_consumption_ref * effi_ref))
        s_dil = 1                            # dimensionless
        
    else:
        # Geometry/velocity mode (Eqs. 18a-18d)
        s_E = radius_exit / radius_exit_ref
        s_shear = speed_jet_exit_ref / speed_jet_exit
        s_dil = s_E * s_shear

        speed_tot_exit = speed_jet_exit + speed_aircraft
        s_E_hat = s_E * np.sqrt(
            speed_tot_exit * speed_aircraft_ref
            / (speed_tot_exit_ref * speed_aircraft)
        )
   
    
    # variations of overall propulsion efficiency can be translated into pressure variations (Eq. 17)
    pr_amb_adj = pr_amb * (1 - effi_ref) / (1 - effi)
    
    # use adjusted number concentration when advanced dilution scaling is applied (Eq. 19)
    numberptc_adj = s_dil**(3/2) * numberptc
  
    # check for extrapolation
    check_extrapolation(Temp_amb, pr_amb_adj, RHice_amb, numberptc_adj, hygrosc, rad_dry)
    
    # input array
    X = np.concatenate((Temp_amb, pr_amb_adj, RHice_amb, numberptc_adj, hygrosc, 
                        rad_dry), axis=1)
    
    # initialize output with ones
    Y = np.ones((X.shape[0], 1)) 
    
    # above 235 K no ice crystals form 
    mask_homFreezingTemp_upperLim = (X[:,0]>homFreezingTemp_upperLim)
    Y[mask_homFreezingTemp_upperLim, :] = 0
    
    # call classification network for temperatures between 230 and 235 K (Eqs. 11-13)
    # everywhere where no ice crystals form, Y is set to zero
    mask_classification = (X[:,0]>=switch_Temp_amb_classification) & (X[:,0]<=homFreezingTemp_upperLim)
    Y[mask_classification, :] = Classification(X[mask_classification,:])
    
    if use_redNetwork:
        # ReducedNet for radii between [10, 100] nm and temperatures below 225 K
        # (only uses inputs Temp_amb, pa, naer)
        mask_redNet = (X[:,5]>=switch_rad_dry_lowerLim) & (X[:,5]<=switch_rad_dry_upperLim) & (X[:,0]<=switch_Temp_amb)
        X_redNet = X[mask_redNet][:, [0, 1, 3]]
        Y_redNet = NumberIceParticles_BASE(X_redNet)
        Y[mask_redNet, :] = Y_redNet
        
        # FullNet for the complementary subspace and everywhere where ice crystals form
        mask_fullNet = (~mask_redNet) & (Y.flatten()==1)
        X_fullNet = X[mask_fullNet, :]
        Y_fullNet = NumberIceParticles_BASE(X_fullNet)
        Y[mask_fullNet, :] = Y_fullNet
    else:
        mask = (Y.flatten()==1)
        Y[mask,:] = NumberIceParticles_BASE(X[mask,:])
    
   
    # Final scaling to the actual number (Eqs. 19, 20)
    a = np.where(Temp_amb <= 230, -3/2, (Temp_amb - 239) / 6)
    Y = (s_E_hat**2) * (s_dil**a) * Y
         
    # multiply with number of engines to get the ice crystal number for the whole aircraft
    Y = nr_engines*Y
    
    return Y


def NumberIceParticles_MultipleAerosolPopulations(Temp_amb, pr_amb, RHice_amb, numberptc, hygrosc, rad_dry,
                                                  radius_exit=None, speed_jet_exit=None, speed_aircraft=None,
                                                  fuel_consumption_tot=None, effi=0.4, nr_engines=4,
                                                  use_redNetwork=True):
    
    ''' 
    Number of formed ice particles for multiple aerosol populations as weighted mean 
    of single aerosol populations.
    The number of populations is inferred from the shape of input variables.
    
    Exactly one input mode must be used:
    1. Geometry/speed mode:
       - radius_exit
       - speed_jet_exit
       - speed_aircraft
    2. Fuel-consumption mode:
       - fuel_consumption_tot
    Do not provide both modes at the same time.
    
    :param Temp_amb: ambient temperature / K
    :type Temp_amb: np.array of shape (nr_samples, 1)
    
    :param pr_amb: ambient pressure / Pa
    :type pr_amb: np.array of shape (nr_samples, 1)
    
    :param RHice_amb: ambient relative humidity over ice / %
    :type RHice_amb: np.array of shape (nr_samples, 1)
    
    :param numberptc: number concentrations of aerosol populations / m^-3
    :type numberptc: np.array of shape (nr_samples, nr_populations)
    
    :param hygrosc: hygroscopicity of aerosol populations / -
    :type hygrosc: np.array of shape (nr_samples, nr_populations)
    
    :param rad_dry: mean dry radii of aerosol populations / m
    :type rad_dry: np.array of shape (nr_samples, nr_populations)
    
    :param radius_exit: engine core exit radius / m
    :type radius_exit: float or np.array of shape (nr_samples, 1), optional

    :param speed_jet_exit: jet exit speed / m s^-1
    :type speed_jet_exit: float or np.array of shape (nr_samples, 1), optional

    :param speed_aircraft: aircraft speed / m s^-1
    :type speed_aircraft: float or np.array of shape (nr_samples, 1), optional
    
    :param fuel_consumption_tot: total fuel consumption of aircraft per flight meter  / kg m^-1
    :type fuel_consumption_tot: float or  np.array of shape (nr_samples, 1) 
    
    :param effi: overall propulsion efficiency, defaults to 0.4
    :type effi: float or  np.array of shape (nr_samples, 1), optional

    :param nr_engines: number of engines, defaults to 4
    :type nr_engines: int or  np.array of shape (nr_samples, 1), optional
    
    :param use_redNetwork: use reduced neural network model, defaults to True
    :type use_redNetwork: bool, optional
    
    :return: number of formed ice particles per flight meter for whole aircraft / m^-1
    :rtype: np.array of shape (nr_samples, 1)
    '''
    
    # Determine the number of populations from the shape of numberptc
    nr_populations = numberptc.shape[1]
    
    # Calculate total number concentration (Eq. 16)
    numberptc_sum = np.sum(numberptc, axis=1).reshape(-1, 1)
    
    # Initialize the total number of ice particles to zero
    Y = np.zeros_like(Temp_amb, dtype=np.float64)
    
    # Loop over each aerosol population and build the weighted mean (Eq. 16)
    for i in range(nr_populations):
        weight = (numberptc[:, i].reshape(-1, 1) / numberptc_sum)
        
        Y_single = NumberIceParticles_SingleAerosolPopulation(
            Temp_amb, pr_amb, RHice_amb, numberptc_sum, 
            hygrosc[:, i].reshape(-1, 1), rad_dry[:, i].reshape(-1, 1),
            radius_exit=radius_exit, speed_jet_exit=speed_jet_exit,
            speed_aircraft=speed_aircraft, fuel_consumption_tot=fuel_consumption_tot,
            effi=effi, nr_engines=nr_engines,
            use_redNetwork=use_redNetwork
        )
        
        # accumulate the weighted number of ice particles (Eq. 16)
        Y += weight * Y_single
    
    return Y   
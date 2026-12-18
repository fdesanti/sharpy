
import os

import sharpy.ASDs
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
from functools import partial 
from functools import partial
import time 
from jax.scipy.special import logsumexp
import numpy as np
import sharpy
import sharpy.PSDs
folder = "GW_injection_example"
 
id = "o4_asds"

# True : sample all 11 parameters with the full prior defined below
# False: sample only chirp mass and mass ratio, everything else fixed at the injected value
SAMPLE_ALL_PARAMETERS = True


psd = sharpy.PSDs.__path__[0] + "/LIGO-P1200087-v18-aLIGO_DESIGN_psd.dat"

asd_ligo = sharpy.ASDs.__path__[0] + "/aligo_O4low.txt"
asd_virgo = sharpy.ASDs.__path__[0] + "/avirgo_O4high_NEW.txt"

# sampling rate (Hz) of the data; the likelihood band is [f_lower, f_upper] = [20, sampling_rate/2] by default
sampling_rate = 1024

SNR = 20

detector_settings = {
        "H1": {
            "asd_file"   : asd_ligo,
            "sampling_rate" : sampling_rate,
            "zero_noise" : True,
        },
        "L1": {
            "asd_file"   : asd_ligo,
            "sampling_rate" : sampling_rate,
            "zero_noise" : True,
        },
        "V1": {
            "asd_file"   : asd_virgo,
            "sampling_rate" : sampling_rate,
            "zero_noise" : True,
        }
            
                }


from sharpy.GW_likelihood import GWNetwork, log_likelihood_det
from sharpy.prior import (PriorDict, aligned_spin_bbh_priors, sharpy_gw_vector, DeltaFunction, Constraint,
                   Uniform, Sine, Cosine, UniformInComponentsChirpMass, UniformInComponentsMassRatio,
                   AlignedSpin, UniformSourceFrame)

# Injected signal (bilby parameter names; tc is relative to the trigger time, in s)
injection = {
    "ra"                  : 3.0,
    "dec"                 : 1.0,
    "luminosity_distance" : 1.0,   # Mpc; placeholder, rescaled below to give network_snr
    "theta_jn"            : np.pi/2,
    "phase"               : np.pi,
    "psi"                 : np.pi/2,
    "chirp_mass"          : 15.0,
    "mass_ratio"          : 0.7,
    "tc"                  : 0.0,
    "chi_1"               : 0.0,
    "chi_2"               : 0.0,
}

# optimal network SNR of the injection: the luminosity distance is rescaled to match it,
# with all other parameters fixed. Set to None to inject at the distance given above.
network_snr = 20.0

gw_network = GWNetwork(detector_settings,
                        injection_parameters = sharpy_gw_vector(injection),
                        target_snr           = network_snr,
                        )
injection["luminosity_distance"] = float(gw_network.luminosity_distance)


batched_detector = gw_network.batched_detector
full_log_likelihood = partial(log_likelihood_det, detector_list=batched_detector)


# Priors, defined as in bilby (see prior.py).
# Full prior: bilby's aligned-spin BBHPriorDict, with the chirp-mass lower bound lowered from 25
# to 10 so that it contains the injection (mc = 15), plus a +-0.1 s window on tc.
full_priors = {
    "mass_1"              : Constraint(5., 100.),
    "mass_2"              : Constraint(5., 100.),
    "chirp_mass"          : UniformInComponentsChirpMass(10., 100.),
    "mass_ratio"          : UniformInComponentsMassRatio(0.125, 1.),
    "luminosity_distance" : UniformSourceFrame(1e2, 5e3),
    "dec"                 : Cosine(),
    "ra"                  : Uniform(0., 2*np.pi, boundary="periodic"),
    "theta_jn"            : Sine(),
    "psi"                 : Uniform(0., np.pi, boundary="periodic"),
    "phase"               : Uniform(0., 2*np.pi, boundary="periodic"),
    "chi_1"               : DeltaFunction(0.0),
    "chi_2"               : DeltaFunction(0.0),
    "tc"                  : Uniform(-0.1, 0.1),
}

if SAMPLE_ALL_PARAMETERS:
    priors = PriorDict(full_priors)
else:
    # only the masses are sampled (same mass prior and mass_1/mass_2 constraints as above);
    # every other parameter is fixed (DeltaFunction) at its injected value
    sampled = ("mass_1", "mass_2", "chirp_mass", "mass_ratio")
    priors  = PriorDict({
        **{k: full_priors[k] for k in sampled},
        **{k: DeltaFunction(v) for k, v in injection.items() if k not in sampled},
    })
print(priors)

d_prior = full_priors["luminosity_distance"]
if not (d_prior.minimum <= injection["luminosity_distance"] <= d_prior.maximum):
    print("WARNING: injected luminosity distance {:.1f} Mpc is outside the prior [{}, {}] Mpc".format(
          injection["luminosity_distance"], d_prior.minimum, d_prior.maximum))

# What run_sharpy needs: it samples in the unit cube, the priors enter through the
# inverse-CDF map inside the wrapped likelihood.
log_likelihood          = priors.wrap_log_likelihood(full_log_likelihood)
prior                   = priors.log_prior
prior_bounds            = priors.prior_bounds
boundary_conditions     = priors.boundary_conditions
parameters_names        = priors.sampled_keys


number_of_particles     = 10000 if SAMPLE_ALL_PARAMETERS else 2000
step_size               = 0.3
alpha                   = 0.95



# separate output folders, so the two modes don't overwrite each other
mode                    = "all_parameters" if SAMPLE_ALL_PARAMETERS else "masses_only"
folder                  = f"{folder}/{mode}/run_{id}"
label                   = f"run_{id}"

if not os.path.exists(folder):
    os.makedirs(folder)

from sharpy.smc_functions import run_sharpy

start     = time.time()





result_dict = run_sharpy(log_likelihood, 
                    prior, 
                    prior_bounds,
                    boundary_conditions, 
                    alpha,
                    number_of_particles, 
                    step_size,   
                    jax.random.PRNGKey(42),
                    folder = ".",
                    label = "run",

                                            
                                                )





samples     = priors.unit_to_sampled(jnp.array(result_dict['posterior_samples']))  # unit cube -> physical
logZ, dlogZ = result_dict['logZ'], result_dict['dlogZ']
# with Constraint priors, sharpy's prior is not renormalised: convert to bilby's convention
logZ        = logZ - priors.log_constraint_fraction()
print("logZ = {:.2f} +/- {:.2f}".format(logZ, dlogZ))
                    

from corner import corner
fig = corner(np.array(samples), 
            show_titles    =True,
            truths     = [injection[k] for k in parameters_names],
            labels          = parameters_names, 
            title_kwargs   = {"fontsize": 12},)

fig.savefig(f"{folder}/{label}_corner.png")


sampling_time = time.time()-start
print("time = {}".format(sampling_time))



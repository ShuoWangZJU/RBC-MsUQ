#!/usr/bin/env python

import korali
import numpy as np
import os
import pandas as pd
from scipy.stats import norm
import sys

from common import exponential_model
from common import FWHM_model
from common import (pdf_norm,
                    pdf_truncnorm,
                    pdf_uniform)

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from utils import get_samples

from prior import (VarConfig,
                   UniformPrior,
                   RatioUniformPrior,
                   comp_variables_dict)

sys.path.insert(0, os.path.join(here, "..", "surrogate"))
sys.path.insert(0, os.path.join(here, "..", "surrogate", 'nn_surrogate')) # beacause of pickle

from nn_surrogate import Surrogate
from mpi4py import MPI

    
def run_experiment_relaxation(k, *,
                              surrogate: Surrogate,
                              m1_file: str,
                              nsamples: int,
                              res_name: str,
                              relax_exp_file: str):
    """
    Infer all parameters of the generative model
    (etam/mu, sigma_tc) -> (tc, z0, zinf, sigma_z) -> y
    at once.
    """

    df = pd.read_csv(relax_exp_file)
    
    samples_m1 = get_samples(m1_file)
    #mu = samples_m1['mu']

    t = df["t"].to_numpy()
    y = df["L_W"].to_numpy()

    def model(ks):
        mu, etam, sigma_tc, tc, z0, zinf, sigma_z = ks["Parameters"]
        #A0 = 132.868
        #v = 0.65
        #mu = 4.5
        #kb = 2.4
        mu_mu   = samples_m1["mu_mu"]
        sig_mu  = samples_m1["sig_mu"]
        
        p_mu_phi  = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
        
        log_likelihood = np.log(np.mean(p_mu_phi))
        
        # use the same form as in Hochmut 1979
        z = exponential_model(z0, zinf, tc, t)
    
        log_likelihood += np.sum(norm.logpdf(y, loc=z, scale=sigma_z))
        
        tc_sim = surrogate.evaluate_relaxation([mu, etam])
    
        log_likelihood += norm.logpdf(tc, loc=tc_sim, scale=sigma_tc)

        ks["logLikelihood"] = log_likelihood

    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = model

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.4
    e["Solver"]["Covariance Scaling"] = 0.06

    conf_mu = comp_variables_dict['mu']
    conf_etam = comp_variables_dict['etam']

    variables = [comp_variables_dict['mu'],
                 comp_variables_dict['etam'],
                 comp_variables_dict['tc'],
                 comp_variables_dict['sigma_tc'],
                 comp_variables_dict['z0'],
                 comp_variables_dict['zinf'],
                 comp_variables_dict['sigma_z']]


    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"
    k.setMPIComm(MPI.COMM_WORLD)
    k.run(e)

def run_experiment_fluctuation(k, *,
                              surrogate: Surrogate,
                              m1_file: str,
                              nsamples: int,
                              res_name: str,
                              fluc_exp_file: str):
    """
    Infer all parameters of the generative model
    (etam/mu, sigma_tc) -> (tc, z0, zinf, sigma_z) -> y
    at once.
    """
    df = pd.read_csv(fluc_exp_file)
    
    samples_m1 = get_samples(m1_file)

    delta_h = df["delta_h"].to_numpy()
    p = df["p"].to_numpy()

    def model(ks):
        # A0, v, mu, kb, sigma_FWHM, FWHM, sigma_p = ks["Parameters"]
        A0, v, mu, kb, sigma_FWHM, FWHM, sigma_p = ks["Parameters"]
        mu_A0   = samples_m1["mu_A0"]
        sig_A0  = samples_m1["sig_A0"]
        mu_v   = samples_m1["mu_v"]
        sig_v  = samples_m1["sig_v"]
        mu_mu   = samples_m1["mu_mu"]
        sig_mu  = samples_m1["sig_mu"]
        
        p_A0_phi  = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
        p_v_phi  = pdf_norm(v, loc=mu_v, scale=sig_v)
        p_mu_phi  = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
        
        log_likelihood = np.log(np.mean(p_A0_phi*p_v_phi*p_mu_phi))

        # use the same form as in Hochmut 1979
        q = FWHM_model(FWHM, delta_h)

        log_likelihood += np.sum(norm.logpdf(p, loc=q, scale=sigma_p))

        FWHM_sim = surrogate.evaluate_fluctuation([A0, v, mu, kb])

        log_likelihood += norm.logpdf(FWHM, loc=FWHM_sim, scale=sigma_FWHM)

        ks["logLikelihood"] = log_likelihood
    
    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = model

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.4
    e["Solver"]["Covariance Scaling"] = 0.06

    conf_mu = comp_variables_dict['mu']
    conf_etam = comp_variables_dict['etam']

    variables = [comp_variables_dict['A0'],
                 comp_variables_dict['v'],
                 comp_variables_dict['mu'],
                 comp_variables_dict['kb'],
                 comp_variables_dict['FWHM'],
                 comp_variables_dict['sigma_FWHM'],
                 comp_variables_dict['sigma_p']]


    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"
    k.setMPIComm(MPI.COMM_WORLD)
    k.run(e)


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Compute posterior distributions for all experiments using the NN surrogate.')
    parser.add_argument('base_dir', type=str, help="The directory that contains the trained states of the NN.")
    parser.add_argument('theta_m1_dir', type=str, help="The posterior distribution of model 1.")
    parser.add_argument('--nsamples', type=int, default=2000, help="Number of samples.")
    parser.add_argument('--relax-exp', type=str, nargs='+', default=[], help="Relaxation experiment files.")
    parser.add_argument('--fluc-exp', type=str, nargs='+', default=[], help="Fluctuation experiment files.")
    parser.add_argument('--output-dir', type=str, default="results_phase_1", help="The directory that will contain the results.")
    parser.add_argument('--cores', type=int, default=4, help="Number of cores to use.")
    args = parser.parse_args(argv)

    surrogate = Surrogate(args.base_dir)
    experiments = []
    output_dir = args.output_dir

    k = korali.Engine()
    #k["Conduit"]["Type"] = "Sequential"
    #k["Conduit"]["Type"] = "Concurrent"
    #k["Conduit"]["Concurrent Jobs"] = args.cores
    k.setMPIComm(MPI.COMM_WORLD)
    k["Conduit"]["Type"] = "Distributed";
    k["Conduit"]["Ranks Per Worker"] = 1;

    #for i, f in enumerate(args.relax_exp):
    #    run_experiment_relaxation(k,
    #                              surrogate=surrogate,
    #                              m1_file=os.path.join(args.theta_m1_dir, 'latest'),
    #                              nsamples=args.nsamples,
    #                              res_name=os.path.join(output_dir, f"relax_{i}"),
    #                              relax_exp_file=f)
    #
    for i, f in enumerate(args.fluc_exp):
        run_experiment_fluctuation(k,
                                   surrogate=surrogate,
                                   m1_file=os.path.join(args.theta_m1_dir, 'latest'),
                                   nsamples=args.nsamples,
                                   res_name=os.path.join(output_dir, "fluctuation"),
                                   fluc_exp_file=f)


if __name__ == "__main__":
    main(sys.argv[1:])

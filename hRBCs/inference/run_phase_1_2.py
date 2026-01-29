#! /usr/bin/env python

import glob
import korali
import numpy as np
import os
import sys

from common import (pdf_norm,
                    pdf_truncnorm,
                    pdf_ratio_normal_truncated,
                    pdf_uniform)
from utils import get_samples

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (comp_variables_dict,
                   VarConfig,
                   RatioUniformPrior)

from mpi4py import MPI

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('results_phase_1_1_dir', type=str, help="The results of the single level inference (phase 1)")
    parser.add_argument('--nsamples', type=int, default=10000, help="Number of samples.")
    parser.add_argument('--output-dir', type=str, default="results_phase_2", help="The directory that will contain the results.")
    parser.add_argument('--cores', type=int, default=4, help="Number of cores to use.")
    args = parser.parse_args()

    base_dir = args.results_phase_1_1_dir

    ndatasets_st = len(glob.glob(os.path.join(base_dir, "stretch*")))

    samples_eq = []
    samples_st = []

    samples_eq.append(get_samples(os.path.join(base_dir, "equilibrium", 'latest')))

    for i in range(ndatasets_st):
        samples_st.append(get_samples(os.path.join(base_dir, f"stretch_{i}", 'latest')))

    conf_A0   = comp_variables_dict['A0']
    conf_v   = comp_variables_dict['v']
    conf_mu  = comp_variables_dict['mu']
    conf_mu_A0   = comp_variables_dict['mu_A0']
    conf_sig_A0   = comp_variables_dict['sig_A0']
    conf_mu_v   = comp_variables_dict['mu_v']
    conf_sig_v   = comp_variables_dict['sig_v']
    conf_mu_mu   = comp_variables_dict['mu_mu']
    conf_sig_mu   = comp_variables_dict['sig_mu']
    conf_sigma_D  = comp_variables_dict['sigma_D']
    conf_sigma_hmin  = comp_variables_dict['sigma_hmin']
    conf_sigma_hmax  = comp_variables_dict['sigma_hmax']
    conf_sigma_Dax  = comp_variables_dict['sigma_Dax']
    conf_sigma_Dtr  = comp_variables_dict['sigma_Dtr']
    conf_lower_sigma_D = comp_variables_dict['lower_sigma_D']
    conf_upper_sigma_D = comp_variables_dict['upper_sigma_D']
    conf_lower_sigma_hmin = comp_variables_dict['lower_sigma_hmin']
    conf_upper_sigma_hmin = comp_variables_dict['upper_sigma_hmin']
    conf_lower_sigma_hmax = comp_variables_dict['lower_sigma_hmax']
    conf_upper_sigma_hmax = comp_variables_dict['upper_sigma_hmax']
    conf_lower_sigma_Dax = comp_variables_dict['lower_sigma_Dax']
    conf_upper_sigma_Dax = comp_variables_dict['upper_sigma_Dax']
    conf_lower_sigma_Dtr = comp_variables_dict['lower_sigma_Dtr']
    conf_upper_sigma_Dtr = comp_variables_dict['upper_sigma_Dtr']

    def log_likelihood(ks):
        mu_A0, sig_A0, mu_v, sig_v, mu_mu, sig_mu, \
        lower_sigma_D, upper_sigma_D, lower_sigma_hmin, upper_sigma_hmin, lower_sigma_hmax, upper_sigma_hmax, \
        lower_sigma_Dax, upper_sigma_Dax, lower_sigma_Dtr, upper_sigma_Dtr = ks["Parameters"]
        l = 0

        for s in samples_eq:
            A0   = s['A0']
            v   = s['v']
            sigma_D   = s['sigma_D']
            sigma_hmin   = s['sigma_hmin']
            sigma_hmax   = s['sigma_hmax']

            p_A0_phi = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
            p_v_phi   = pdf_truncnorm(v, a=0, b=1, loc=mu_v, scale=sig_v)
            p_sigma_D_phi = pdf_uniform(sigma_D, a=lower_sigma_D, b=lower_sigma_D+upper_sigma_D)
            p_sigma_hmin_phi = pdf_uniform(sigma_hmin, a=lower_sigma_hmin, b=lower_sigma_hmin+upper_sigma_hmin)
            p_sigma_hmax_phi = pdf_uniform(sigma_hmax, a=lower_sigma_hmax, b=lower_sigma_hmax+upper_sigma_hmax)

            p_A0   = conf_A0.prior.pdf(A0)
            p_v   = conf_v.prior.pdf(v)
            p_sigma_D   = conf_sigma_D.prior.pdf(sigma_D)
            p_sigma_hmin   = conf_sigma_hmin.prior.pdf(sigma_hmin)
            p_sigma_hmax   = conf_sigma_hmax.prior.pdf(sigma_hmax)

            l += np.log(np.mean(p_A0_phi * p_v_phi * p_sigma_D_phi * p_sigma_hmin_phi * p_sigma_hmax_phi / (p_A0 * p_v * p_sigma_D * p_sigma_hmin * p_sigma_hmax)))

        for s in samples_st:
            v  = s['v']
            mu = s['mu']
            sigma_Dax   = s['sigma_Dax']
            sigma_Dtr   = s['sigma_Dtr']
            #kb = s['kb']

            p_v_phi  = pdf_truncnorm(v,  a=0,  b=1,  loc=mu_v,  scale=sig_v)
            p_mu_phi = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
            p_sigma_Dax_phi = pdf_uniform(sigma_Dax, a=lower_sigma_Dax, b=lower_sigma_Dax+upper_sigma_Dax)
            p_sigma_Dtr_phi = pdf_uniform(sigma_Dtr, a=lower_sigma_Dtr, b=lower_sigma_Dtr+upper_sigma_Dtr)
            #p_kb_phi = pdf_truncnorm(kb, a=conf_kb.low(), b=conf_kb.high(), loc=mu_kb, scale=sig_kb)

            p_v  = conf_v.prior.pdf(v)
            p_mu = conf_mu.prior.pdf(mu)
            p_sigma_Dax   = conf_sigma_Dax.prior.pdf(sigma_Dax)
            p_sigma_Dtr   = conf_sigma_Dtr.prior.pdf(sigma_Dtr)
            #p_kb = conf_kb.prior.pdf(kb)

            l += np.log(np.mean(p_v_phi * p_mu_phi * p_sigma_Dax_phi * p_sigma_Dtr_phi / (p_v * p_mu * p_sigma_Dax * p_sigma_Dtr)))

        

        ks["logLikelihood"] = l

    e = korali.Experiment()
    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    e["Variables"] = [
        {"Name": "mu_A0",
         "Prior Distribution": "Prior mu_A0"},
        {"Name": "sig_A0",
         "Prior Distribution": "Prior sig_A0"},

        {"Name": "mu_v",
         "Prior Distribution": "Prior mu_v"},
        {"Name": "sig_v",
         "Prior Distribution": "Prior sig_v"},

        {"Name": "mu_mu",
         "Prior Distribution": "Prior mu_mu"},
        {"Name": "sig_mu",
         "Prior Distribution": "Prior sig_mu"},

        {"Name": "lower_sigma_D",
         "Prior Distribution": "Prior lower_sigma_D"},
        {"Name": "upper_sigma_D",
         "Prior Distribution": "Prior upper_sigma_D"},

        {"Name": "lower_sigma_hmin",
         "Prior Distribution": "Prior lower_sigma_hmin"},
        {"Name": "upper_sigma_hmin",
         "Prior Distribution": "Prior upper_sigma_hmin"},

        {"Name": "lower_sigma_hmax",
         "Prior Distribution": "Prior lower_sigma_hmax"},
        {"Name": "upper_sigma_hmax",
         "Prior Distribution": "Prior upper_sigma_hmax"},

        {"Name": "lower_sigma_Dax",
         "Prior Distribution": "Prior lower_sigma_Dax"},
        {"Name": "upper_sigma_Dax",
         "Prior Distribution": "Prior upper_sigma_Dax"},

        {"Name": "lower_sigma_Dtr",
         "Prior Distribution": "Prior lower_sigma_Dtr"},
        {"Name": "upper_sigma_Dtr",
         "Prior Distribution": "Prior upper_sigma_Dtr"}
    ]

    e["Distributions"] = [
        {"Name": "Prior mu_A0",
         "Type": "Univariate/Uniform",
         "Minimum": conf_A0.low(),
         "Maximum": conf_A0.high()},
        {"Name": "Prior sig_A0",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_A0.low(),
         "Maximum": conf_sig_A0.high()},

        {"Name": "Prior mu_v",
         "Type": "Univariate/Uniform",
         "Minimum": conf_v.low(),
         "Maximum": conf_v.high()},
        {"Name": "Prior sig_v",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_v.low(),
         "Maximum": conf_sig_v.high()},

        {"Name": "Prior mu_mu",
         "Type": "Univariate/Uniform",
         "Minimum": conf_mu.low(),
         "Maximum": conf_mu.high()},
        {"Name": "Prior sig_mu",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_mu.low(),
         "Maximum": conf_sig_mu.high()},

        {"Name": "Prior lower_sigma_D",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_D.low(),
         "Maximum": conf_lower_sigma_D.high()},
        {"Name": "Prior upper_sigma_D",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_D.low(),
         "Maximum": conf_upper_sigma_D.high()},

        {"Name": "Prior lower_sigma_hmin",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_hmin.low(),
         "Maximum": conf_lower_sigma_hmin.high()},
        {"Name": "Prior upper_sigma_hmin",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_hmin.low(),
         "Maximum": conf_upper_sigma_hmin.high()},

        {"Name": "Prior lower_sigma_hmax",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_hmax.low(),
         "Maximum": conf_lower_sigma_hmax.high()},
        {"Name": "Prior upper_sigma_hmax",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_hmax.low(),
         "Maximum": conf_upper_sigma_hmax.high()},

        {"Name": "Prior lower_sigma_Dax",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_Dax.low(),
         "Maximum": conf_lower_sigma_Dax.high()},
        {"Name": "Prior upper_sigma_Dax",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_Dax.low(),
         "Maximum": conf_upper_sigma_Dax.high()},

        {"Name": "Prior lower_sigma_Dtr",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_Dtr.low(),
         "Maximum": conf_lower_sigma_Dtr.high()},
        {"Name": "Prior upper_sigma_Dtr",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_Dtr.low(),
         "Maximum": conf_upper_sigma_Dtr.high()}
    ]

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = args.nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.4
    e["Solver"]["Covariance Scaling"] = 0.06

    e["Console Output"]["Verbosity"] = "Detailed"
    e["File Output"]["Path"] = args.output_dir
    e["Random Seed"] = 0xC0FFEE

    k = korali.Engine()
    #k["Conduit"]["Type"] = "Concurrent"
    #k["Conduit"]["Concurrent Jobs"] = args.cores
    #k["Conduit"]["Type"] = "Sequential"
    k.setMPIComm(MPI.COMM_WORLD)
    k["Conduit"]["Type"] = "Distributed";
    k["Conduit"]["Ranks Per Worker"] = 1;
    k.run(e)

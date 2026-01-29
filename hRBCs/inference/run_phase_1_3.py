#!/usr/bin/env python

import korali
import numpy as np
import os
import sys

from common import (pdf_norm,
                    pdf_truncnorm,
                    pdf_uniform)
from utils import get_samples

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (comp_variables_dict,
                   VarConfig,
                   UniformPrior,
                   RatioUniformPrior)

from mpi4py import MPI

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('results_phase_2_dir', type=str, help="The results of the hyper-parameters inference (phase 2)")
    parser.add_argument('--nsamples', type=int, default=10000, help="Number of samples.")
    parser.add_argument('--output-dir', type=str, default="results_phase_3_thetanew", help="The directory that will contain the results.")
    parser.add_argument('--cores', type=int, default=4, help="Number of cores to use.")
    args = parser.parse_args()

    samples = get_samples(os.path.join(args.results_phase_2_dir, 'latest'))

    conf_A0  = comp_variables_dict["A0"]
    conf_v  = comp_variables_dict["v"]
    conf_mu = comp_variables_dict["mu"]
    conf_sigma_D  = comp_variables_dict['sigma_D']
    conf_sigma_hmin  = comp_variables_dict['sigma_hmin']
    conf_sigma_hmax  = comp_variables_dict['sigma_hmax']
    conf_sigma_Dax  = comp_variables_dict['sigma_Dax']
    conf_sigma_Dtr  = comp_variables_dict['sigma_Dtr']

    def log_likelihood(ks):
        A0, v, mu, sigma_D, sigma_hmin, sigma_hmax, sigma_Dax, sigma_Dtr = ks["Parameters"]

        mu_A0   = samples["mu_A0"]
        sig_A0  = samples["sig_A0"]
        mu_v   = samples["mu_v"]
        sig_v  = samples["sig_v"]
        mu_mu  = samples["mu_mu"]
        sig_mu = samples["sig_mu"]
        lower_sigma_D = samples["lower_sigma_D"]
        upper_sigma_D = samples["upper_sigma_D"]
        lower_sigma_hmin = samples["lower_sigma_hmin"]
        upper_sigma_hmin = samples["upper_sigma_hmin"]
        lower_sigma_hmax = samples["lower_sigma_hmax"]
        upper_sigma_hmax = samples["upper_sigma_hmax"]
        lower_sigma_Dax = samples["lower_sigma_Dax"]
        upper_sigma_Dax = samples["upper_sigma_Dax"]
        lower_sigma_Dtr = samples["lower_sigma_Dtr"]
        upper_sigma_Dtr = samples["upper_sigma_Dtr"]

        p_A0_phi  = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
        p_v_phi       = pdf_truncnorm(v, a=0, b=1, loc=mu_v, scale=sig_v)
        p_mu_phi      = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
        p_sigma_D_phi = pdf_uniform(sigma_D, a=lower_sigma_D, b=lower_sigma_D+upper_sigma_D)
        p_sigma_hmin_phi = pdf_uniform(sigma_hmin, a=lower_sigma_hmin, b=lower_sigma_hmin+upper_sigma_hmin)
        p_sigma_hmax_phi = pdf_uniform(sigma_hmax, a=lower_sigma_hmax, b=lower_sigma_hmax+upper_sigma_hmax)
        p_sigma_Dax_phi = pdf_uniform(sigma_Dax, a=lower_sigma_Dax, b=lower_sigma_Dax+upper_sigma_Dax)
        p_sigma_Dtr_phi = pdf_uniform(sigma_Dtr, a=lower_sigma_Dtr, b=lower_sigma_Dtr+upper_sigma_Dtr)

        ks["logLikelihood"] = np.log(np.mean(p_A0_phi * p_v_phi * p_mu_phi * p_sigma_D_phi * p_sigma_hmin_phi * p_sigma_hmax_phi * p_sigma_Dax_phi * p_sigma_Dtr_phi))


    e = korali.Experiment()
    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    # variables = [
    #     comp_variables_dict["v"],
    #     comp_variables_dict["mu"],
    #     comp_variables_dict["kb"],
    #     comp_variables_dict["b2"],
    #     VarConfig(name="etam_mu",
    #               prior=RatioUniformPrior(a=conf_etam.low(), b=conf_etam.high(),
    #                                       c=conf_mu.low(), d=conf_mu.high()))
    # ]
    # Here we need "large enough" bounds, so we do it manually.
    variables = [
        comp_variables_dict["A0"],
        comp_variables_dict["v"],
        VarConfig(name="mu",
                  prior=UniformPrior(a=0, b=20)),
        comp_variables_dict["sigma_D"],
        comp_variables_dict["sigma_hmin"],
        comp_variables_dict["sigma_hmax"],
        comp_variables_dict["sigma_Dax"],
        comp_variables_dict["sigma_Dtr"]
    ]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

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

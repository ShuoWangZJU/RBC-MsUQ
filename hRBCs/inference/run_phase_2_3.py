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
    conf_kb   = comp_variables_dict['kb']
    conf_etam  = comp_variables_dict['etam']
    conf_tc  = comp_variables_dict['tc']
    conf_z0  = comp_variables_dict['z0']
    conf_zinf  = comp_variables_dict['zinf']
    conf_sigma_z  = comp_variables_dict['sigma_z']
    conf_FWHM  = comp_variables_dict['FWHM']
    conf_sigma_p  = comp_variables_dict['sigma_p']

    def log_likelihood(ks):
        A0, v, mu, kb, etam, tc, z0, zinf, sigma_z, FWHM, sigma_p = ks["Parameters"]

        mu_A0   = samples["mu_A0"]
        sig_A0  = samples["sig_A0"]
        mu_v   = samples["mu_v"]
        sig_v  = samples["sig_v"]
        mu_mu  = samples["mu_mu"]
        sig_mu = samples["sig_mu"]
        mu_kb   = samples["mu_kb"]
        sig_kb  = samples["sig_kb"]
        mu_etam  = samples["mu_etam"]
        sig_etam = samples["sig_etam"]
        mu_tc = samples["mu_tc"]
        sig_tc = samples["sig_tc"]
        mu_z0 = samples["mu_z0"]
        sig_z0 = samples["sig_z0"]
        mu_zinf = samples["mu_zinf"]
        sig_zinf = samples["sig_zinf"]
        lower_sigma_z = samples["lower_sigma_z"]
        upper_sigma_z = samples["upper_sigma_z"]
        mu_FWHM = samples["mu_FWHM"]
        sig_FWHM = samples["sig_FWHM"]
        lower_sigma_p = samples["lower_sigma_p"]
        upper_sigma_p = samples["upper_sigma_p"]

        p_A0_phi  = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
        p_v_phi       = pdf_truncnorm(v, a=0, b=1, loc=mu_v, scale=sig_v)
        p_mu_phi      = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
        p_kb_phi       = pdf_norm(kb, loc=mu_kb, scale=sig_kb)
        p_etam_phi      = pdf_norm(etam, loc=mu_etam, scale=sig_etam)
        p_tc_phi      = pdf_norm(tc, loc=mu_tc, scale=sig_tc)
        p_z0_phi      = pdf_norm(z0, loc=mu_z0, scale=sig_z0)
        p_zinf_phi      = pdf_norm(zinf, loc=mu_zinf, scale=sig_zinf)
        p_sigma_z_phi = pdf_uniform(sigma_z, a=lower_sigma_z, b=lower_sigma_z+upper_sigma_z)
        p_FWHM_phi      = pdf_norm(FWHM, loc=mu_FWHM, scale=sig_FWHM)
        p_sigma_p_phi = pdf_uniform(sigma_p, a=lower_sigma_p, b=lower_sigma_p+upper_sigma_p)

        ks["logLikelihood"] = np.log(np.mean(p_A0_phi * p_v_phi * p_mu_phi * p_kb_phi * p_etam_phi * p_tc_phi * p_z0_phi * p_zinf_phi * p_sigma_z_phi * p_FWHM_phi * p_sigma_p_phi))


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
        comp_variables_dict["kb"],
        comp_variables_dict["etam"],
        comp_variables_dict["tc"],
        comp_variables_dict["z0"],
        comp_variables_dict["zinf"],
        comp_variables_dict["sigma_z"],
        comp_variables_dict["FWHM"],
        comp_variables_dict["sigma_p"]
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

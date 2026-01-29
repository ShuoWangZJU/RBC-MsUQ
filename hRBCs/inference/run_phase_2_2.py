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
    parser.add_argument('results_phase_2_1_dir', type=str, help="The results of the single level inference (phase 1)")
    parser.add_argument('--nsamples', type=int, default=10000, help="Number of samples.")
    parser.add_argument('--output-dir', type=str, default="results_phase_2", help="The directory that will contain the results.")
    parser.add_argument('--cores', type=int, default=4, help="Number of cores to use.")
    args = parser.parse_args()

    base_dir = args.results_phase_2_1_dir

    ndatasets_re = len(glob.glob(os.path.join(base_dir, "relax*")))

    samples_re = []
    samples_fl = []

    for i in range(ndatasets_re):
        samples_re.append(get_samples(os.path.join(base_dir, f"relax_{i}", 'latest')))

    samples_fl.append(get_samples(os.path.join(base_dir, "fluctuation", 'latest')))

    conf_A0   = comp_variables_dict['A0']
    conf_v   = comp_variables_dict['v']
    conf_mu  = comp_variables_dict['mu']
    conf_kb   = comp_variables_dict['kb']
    conf_etam  = comp_variables_dict['etam']
    conf_mu_A0   = comp_variables_dict['mu_A0']
    conf_sig_A0   = comp_variables_dict['sig_A0']
    conf_mu_v   = comp_variables_dict['mu_v']
    conf_sig_v   = comp_variables_dict['sig_v']
    conf_mu_mu   = comp_variables_dict['mu_mu']
    conf_sig_mu   = comp_variables_dict['sig_mu']
    conf_mu_kb   = comp_variables_dict['mu_kb']
    conf_sig_kb   = comp_variables_dict['sig_kb']
    conf_mu_etam   = comp_variables_dict['mu_etam']
    conf_sig_etam   = comp_variables_dict['sig_etam']
    conf_tc  = comp_variables_dict['tc']
    conf_z0  = comp_variables_dict['z0']
    conf_zinf  = comp_variables_dict['zinf']
    conf_sigma_z  = comp_variables_dict['sigma_z']
    conf_FWHM  = comp_variables_dict['FWHM']
    conf_sigma_p  = comp_variables_dict['sigma_p']
    conf_mu_tc = comp_variables_dict['mu_tc']
    conf_sig_tc = comp_variables_dict['sig_tc']
    conf_mu_z0 = comp_variables_dict['mu_z0']
    conf_sig_z0 = comp_variables_dict['sig_z0']
    conf_mu_zinf = comp_variables_dict['mu_zinf']
    conf_sig_zinf = comp_variables_dict['sig_zinf']
    conf_lower_sigma_z = comp_variables_dict['lower_sigma_z']
    conf_upper_sigma_z = comp_variables_dict['upper_sigma_z']
    conf_mu_FWHM = comp_variables_dict['mu_FWHM']
    conf_sig_FWHM = comp_variables_dict['sig_FWHM']
    conf_lower_sigma_p = comp_variables_dict['lower_sigma_p']
    conf_upper_sigma_p = comp_variables_dict['upper_sigma_p']

    def log_likelihood(ks):
        mu_A0, sig_A0, mu_v, sig_v, mu_mu, sig_mu, mu_kb, sig_kb, mu_etam, sig_etam, \
        mu_tc, sig_tc, mu_z0, sig_z0, mu_zinf, sig_zinf, lower_sigma_z, upper_sigma_z, \
        mu_FWHM, sig_FWHM, lower_sigma_p, upper_sigma_p = ks["Parameters"]
        l = 0

        for s in samples_re:
            mu   = s['mu']
            etam   = s['etam']
            tc   = s['tc']
            z0   = s['z0']
            zinf   = s['zinf']
            sigma_z   = s['sigma_z']

            p_mu_phi = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
            p_etam_phi = pdf_norm(etam, loc=mu_etam, scale=sig_etam)
            p_tc_phi = pdf_norm(tc, loc=mu_tc, scale=sig_tc)
            p_z0_phi = pdf_norm(z0, loc=mu_z0, scale=sig_z0)
            p_zinf_phi = pdf_norm(zinf, loc=mu_zinf, scale=sig_zinf)
            p_sigma_z_phi = pdf_uniform(sigma_z, a=lower_sigma_z, b=lower_sigma_z+upper_sigma_z)

            p_mu   = conf_mu.prior.pdf(mu)
            p_etam   = conf_etam.prior.pdf(etam)
            p_tc   = conf_tc.prior.pdf(tc)
            p_z0   = conf_z0.prior.pdf(z0)
            p_zinf   = conf_zinf.prior.pdf(zinf)
            p_sigma_z   = conf_sigma_z.prior.pdf(sigma_z)

            l += np.log(np.mean(p_mu_phi * p_etam_phi * p_tc_phi * p_z0_phi * p_zinf_phi * p_sigma_z_phi / (p_mu * p_etam * p_tc * p_z0 * p_zinf * p_sigma_z)))

        for s in samples_fl:
            A0  = s['A0']
            v  = s['v']
            mu = s['mu']
            kb = s['kb']
            FWHM = s['FWHM']
            sigma_p   = s['sigma_p']
            #kb = s['kb']

            p_A0_phi = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
            p_v_phi  = pdf_truncnorm(v,  a=0,  b=1,  loc=mu_v,  scale=sig_v)
            p_mu_phi = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
            p_kb_phi = pdf_norm(kb, loc=mu_kb, scale=sig_kb)
            p_FWHM_phi = pdf_norm(FWHM, loc=mu_FWHM, scale=sig_FWHM)
            p_sigma_p_phi = pdf_uniform(sigma_p, a=lower_sigma_p, b=lower_sigma_p+upper_sigma_p)
            #p_kb_phi = pdf_truncnorm(kb, a=conf_kb.low(), b=conf_kb.high(), loc=mu_kb, scale=sig_kb)

            p_A0 = conf_A0.prior.pdf(A0)
            p_v  = conf_v.prior.pdf(v)
            p_mu = conf_mu.prior.pdf(mu)
            p_kb = conf_kb.prior.pdf(kb)
            p_FWHM = conf_FWHM.prior.pdf(FWHM)
            p_sigma_p   = conf_sigma_p.prior.pdf(sigma_p)
            #p_kb = conf_kb.prior.pdf(kb)

            l += np.log(np.mean(p_A0_phi * p_v_phi * p_mu_phi * p_kb_phi * p_FWHM_phi * p_sigma_p_phi / (p_A0 * p_v * p_mu * p_kb * p_FWHM * p_sigma_p)))

        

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

        {"Name": "mu_kb",
         "Prior Distribution": "Prior mu_kb"},
        {"Name": "sig_kb",
         "Prior Distribution": "Prior sig_kb"},

        {"Name": "mu_etam",
         "Prior Distribution": "Prior mu_etam"},
        {"Name": "sig_etam",
         "Prior Distribution": "Prior sig_etam"},

        {"Name": "mu_tc",
         "Prior Distribution": "Prior mu_tc"},
        {"Name": "sig_tc",
         "Prior Distribution": "Prior sig_tc"},

        {"Name": "mu_z0",
         "Prior Distribution": "Prior mu_z0"},
        {"Name": "sig_z0",
         "Prior Distribution": "Prior sig_z0"},

        {"Name": "mu_zinf",
         "Prior Distribution": "Prior mu_zinf"},
        {"Name": "sig_zinf",
         "Prior Distribution": "Prior sig_zinf"},

        {"Name": "lower_sigma_z",
         "Prior Distribution": "Prior lower_sigma_z"},
        {"Name": "upper_sigma_z",
         "Prior Distribution": "Prior upper_sigma_z"},

        {"Name": "mu_FWHM",
         "Prior Distribution": "Prior mu_FWHM"},
        {"Name": "sig_FWHM",
         "Prior Distribution": "Prior sig_FWHM"},

        {"Name": "lower_sigma_p",
         "Prior Distribution": "Prior lower_sigma_p"},
        {"Name": "upper_sigma_p",
         "Prior Distribution": "Prior upper_sigma_p"}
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

        {"Name": "Prior mu_kb",
         "Type": "Univariate/Uniform",
         "Minimum": conf_kb.low(),
         "Maximum": conf_kb.high()},
        {"Name": "Prior sig_kb",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_kb.low(),
         "Maximum": conf_sig_kb.high()},

        {"Name": "Prior mu_etam",
         "Type": "Univariate/Uniform",
         "Minimum": conf_etam.low(),
         "Maximum": conf_etam.high()},
        {"Name": "Prior sig_etam",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_etam.low(),
         "Maximum": conf_sig_etam.high()},

        {"Name": "Prior mu_tc",
         "Type": "Univariate/Uniform",
         "Minimum": conf_mu_tc.low(),
         "Maximum": conf_mu_tc.high()},
        {"Name": "Prior sig_tc",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_tc.low(),
         "Maximum": conf_sig_tc.high()},

        {"Name": "Prior mu_z0",
         "Type": "Univariate/Uniform",
         "Minimum": conf_mu_z0.low(),
         "Maximum": conf_mu_z0.high()},
        {"Name": "Prior sig_z0",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_z0.low(),
         "Maximum": conf_sig_z0.high()},

        {"Name": "Prior mu_zinf",
         "Type": "Univariate/Uniform",
         "Minimum": conf_mu_zinf.low(),
         "Maximum": conf_mu_zinf.high()},
        {"Name": "Prior sig_zinf",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_zinf.low(),
         "Maximum": conf_sig_zinf.high()},

        {"Name": "Prior lower_sigma_z",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_z.low(),
         "Maximum": conf_lower_sigma_z.high()},
        {"Name": "Prior upper_sigma_z",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_z.low(),
         "Maximum": conf_upper_sigma_z.high()},

        {"Name": "Prior mu_FWHM",
         "Type": "Univariate/Uniform",
         "Minimum": conf_mu_FWHM.low(),
         "Maximum": conf_mu_FWHM.high()},
        {"Name": "Prior sig_FWHM",
         "Type": "Univariate/Uniform",
         "Minimum": conf_sig_FWHM.low(),
         "Maximum": conf_sig_FWHM.high()},

        {"Name": "Prior lower_sigma_p",
         "Type": "Univariate/Uniform",
         "Minimum": conf_lower_sigma_p.low(),
         "Maximum": conf_lower_sigma_p.high()},
        {"Name": "Prior upper_sigma_p",
         "Type": "Univariate/Uniform",
         "Minimum": conf_upper_sigma_p.low(),
         "Maximum": conf_upper_sigma_p.high()}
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

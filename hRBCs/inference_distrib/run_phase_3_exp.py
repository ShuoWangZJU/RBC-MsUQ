#!/usr/bin/env python

import korali
import numpy as np
import os
import pandas as pd
from scipy.stats import norm
import sys

from common import (exponential_model,
                    pdf_norm,
                    pdf_truncnorm,
                    pdf_ratio_normal_truncated)

try:
    from tqdm import trange
except(ImportError):
    print("tqdm module not found, install it to see a progress bar during preprocessing.")
    trange = range

from utils import get_samples

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (VarConfig,
                   UniformPrior,
                   RatioUniformPrior,
                   comp_variables_dict)

sys.path.insert(0, os.path.join(here, "..", "surrogate"))
sys.path.insert(0, os.path.join(here, "..", "surrogate", 'nn_surrogate')) # beacuse of pickle

from nn_surrogate import Surrogate

RA = np.sqrt(135/(4*np.pi))

def run_experiment_equilibrium(k,
                               *,
                               surrogate: Surrogate,
                               phase_1_file: str,
                               phase_2_file: str,
                               nsamples: int,
                               res_name: str,
                               D_ref:    float=7.82,
                               hmin_ref: float=0.81,
                               hmax_ref: float=2.58):

    conf_A0   = comp_variables_dict['A0']
    conf_v   = comp_variables_dict['v']
    #conf_mu  = comp_variables_dict['mu']
    #conf_kb  = comp_variables_dict['kb']

    psi_samples = get_samples(phase_2_file)
    theta_samples = get_samples(phase_1_file)

    # samples of the posterior of hyperparameters (from phase 2)
    mu_A0   = psi_samples["mu_A0"]
    sig_A0  = psi_samples["sig_A0"]
    mu_v   = psi_samples["mu_v"]
    sig_v  = psi_samples["sig_v"]
    #mu_mu  = psi_samples["mu_mu"]
    #sig_mu = psi_samples["sig_mu"]
    #mu_kb  = psi_samples["mu_kb"]
    #sig_kb = psi_samples["sig_kb"]

    # samples from the posterior parameters of single level (from phase 1)
    A0_1   = theta_samples['A0']
    v_1   = theta_samples['v']

    # precompute bik
    b = np.zeros_like(mu_v)

    p_A0_1 = conf_A0.prior.pdf(A0_1)
    p_v_1 = conf_v.prior.pdf(v_1)

    print("Preprocessing for equilibrium experiment:")
    for i in trange(len(b)):
        p_A0_1_phi = pdf_norm(A0_1, loc=mu_A0[i], scale=sig_A0[i])
        p_v_1_phi = pdf_truncnorm(v_1, a=0, b=1, loc=mu_v[i], scale=sig_v[i])

        b[i] = np.mean(p_A0_1_phi * p_v_1_phi / (p_A0_1 * p_v_1))
        b[i] = max([1e-6, b[i]]) # TODO



    def log_likelihood(ks):
        A0, v, sigma1, sigma2, sigma3 = ks['Parameters']

        mu = 4.5 # arbitrary (non sensitive)
        kb = 2.4 # arbitrary (non sensitive)
        etam = 0.38 # arbitrary (non sensitive)

        D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v])

        log_p_data_knowing_theta = norm.logpdf(D_ref, loc=D, scale=D*sigma1) \
            + norm.logpdf(hmin_ref, loc=hmin, scale=hmin*sigma2) \
            + norm.logpdf(hmax_ref, loc=hmax, scale=hmax*sigma3)

        p_A0_phi = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
        p_v_phi = pdf_truncnorm(v, a=0, b=1, loc=mu_v, scale=sig_v)

        l = log_p_data_knowing_theta + np.log(np.mean(p_A0_phi * p_v_phi / b))

        ks["logLikelihood"] = l


    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.6

    variables = [comp_variables_dict['A0'],
                 comp_variables_dict['v'],
                 VarConfig(name="sigma1",
                           prior=UniformPrior(a=1e-4, b=0.1)),
                 VarConfig(name="sigma2",
                           prior=UniformPrior(a=1e-4, b=0.5)),
                 VarConfig(name="sigma3",
                           prior=UniformPrior(a=1e-4, b=0.5))]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"

    k.run(e)



def run_experiment_stretching(k, *,
                              surrogate: Surrogate,
                              phase_1_file: str,
                              phase_2_file: str,
                              nsamples: int,
                              res_name: str,
                              csv_ref: str):

    df = pd.read_csv(csv_ref)

    Fext   = df["Fext"].tolist()
    D0_ref = df["D0"].to_numpy()
    D1_ref = df["D1"].to_numpy()

    #conf_A0 = comp_variables_dict['A0']
    conf_v  = comp_variables_dict['v']
    conf_mu = comp_variables_dict['mu']
    #conf_kb = comp_variables_dict['kb']

    psi_samples   = get_samples(phase_2_file)
    theta_samples = get_samples(phase_1_file)

    # samples of the posterior of hyperparameters (from phase 2)
    #mu_A0  = psi_samples["mu_A0"]
    #sig_A0 = psi_samples["sig_A0"]
    mu_v   = psi_samples["mu_v"]
    sig_v  = psi_samples["sig_v"]
    mu_mu  = psi_samples["mu_mu"]
    sig_mu = psi_samples["sig_mu"]
    #mu_kb  = psi_samples["mu_kb"]
    #sig_kb = psi_samples["sig_kb"]

    # samples from the posterior parameters of single level (from phase 1)
    #A0_1 = theta_samples['A0']
    v_1  = theta_samples['v']
    mu_1 = theta_samples['mu']
    #kb_1 = theta_samples['kb']

    # precompute bik
    b = np.zeros_like(mu_v)

    #p_A0_1 = conf_A0.prior.pdf(A0_1)
    p_v_1  = conf_v.prior.pdf(v_1)
    p_mu_1 = conf_mu.prior.pdf(mu_1)
    #p_kb_1 = conf_kb.prior.pdf(kb_1)

    print(f"Preprocessing for stretching experiment ({os.path.basename(csv_ref)}):")
    for i in trange(len(b)):
        #p_A0_1_phi = pdf_norm(A0_1, loc=mu_A0[i], scale=sig_A0[i])
        p_v_1_phi  = pdf_truncnorm(v_1, a=0, b=1, loc=mu_v[i], scale=sig_v[i])
        p_mu_1_phi = pdf_norm(mu_1, loc=mu_mu[i], scale=sig_mu[i])
        #p_kb_1_phi = pdf_truncnorm(kb_1, a=conf_kb.low(), b=conf_kb.high(), loc=mu_kb[i], scale=sig_kb[i])
        b[i] = np.mean(p_v_1_phi * p_mu_1_phi / (p_v_1 * p_mu_1))
        b[i] = max([1e-6, b[i]]) # TODO

    def log_likelihood(ks):
        v, mu, sigma0, sigma1 = ks['Parameters']

        A0 = 132.868
        kb = 2.4
        etam = 0.38 # arbitrary (non sensitive)
        
        D0, D1 = surrogate.evaluate_stretching([A0, v, mu, kb, etam], Fext)
        D0 = np.array(D0)
        D1 = np.array(D1)

        log_p_data_knowing_theta = \
            + np.sum(norm.logpdf(D0_ref, loc=D0, scale=sigma0)) \
            + np.sum(norm.logpdf(D1_ref, loc=D1, scale=sigma1))

        #p_A0_phi = pdf_norm(A0, loc=mu_A0, scale=sig_A0)
        p_v_phi  = pdf_truncnorm(v, a=0, b=1, loc=mu_v, scale=sig_v)
        p_mu_phi = pdf_norm(mu, loc=mu_mu, scale=sig_mu)
        #p_kb_phi = pdf_truncnorm(kb, a=conf_kb.low(), b=conf_kb.high(), loc=mu_kb, scale=sig_kb)

        l = log_p_data_knowing_theta + np.log(np.mean((p_v_phi * p_mu_phi) / b))

        ks["logLikelihood"] = l


    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.8
    e["Solver"]["Covariance Scaling"] = 0.04

    variables = [comp_variables_dict['v'],
                 comp_variables_dict['mu'],
                 VarConfig(name="sigma0",
                           prior=UniformPrior(a=0.0, b=1.0)),
                 VarConfig(name="sigma1",
                           prior=UniformPrior(a=0.0, b=2.0))]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"

    k.run(e)





def run_experiment_relaxation(k, *,
                              surrogate: Surrogate,
                              phase_1_file: str,
                              phase_2_file: str,
                              nsamples: int,
                              res_name: str,
                              csv_ref: str):


    df = pd.read_csv(csv_ref)

    t = df["t"].to_numpy()
    y = df["L_W"].to_numpy()

    conf_mu   = comp_variables_dict['mu']
    conf_etam = comp_variables_dict['etam']
    conf_etam_mu = VarConfig(name="etam_mu",
                             prior=RatioUniformPrior(a=conf_etam.low(), b=conf_etam.high(),
                                                     c=conf_mu.low(), d=conf_mu.high()))
    psi_samples = get_samples(phase_2_file)
    theta_samples = get_samples(phase_1_file)

    # samples of the posterior of hyperparameters (from phase 2)
    mu_etam_mu  = psi_samples["mu_etam_mu"]
    sig_etam_mu = psi_samples["sig_etam_mu"]

    # samples from the posterior parameters of single level (from phase 1)
    etam_mu_1 = theta_samples['etam_mu']

    # precompute bik
    b = np.zeros_like(mu_etam_mu)

    p_etam_mu_1 = conf_etam_mu.prior.pdf(etam_mu_1)

    print(f"Preprocessing for relaxation experiment ({os.path.basename(csv_ref)}):")
    for i in trange(len(b)):
        p_etam_mu_1_phi  = norm.pdf(etam_mu_1, loc=mu_etam_mu[i], scale=sig_etam_mu[i])
        b[i] = np.mean(p_etam_mu_1_phi / (p_etam_mu_1))
        b[i] = max([1e-6, b[i]]) # TODO

    def log_likelihood(ks):
        etam_mu, sigma_tc, tc, z0, zinf, sigma_z = ks["Parameters"]
        A0 = 132.868
        v = 0.65
        mu = 4
        kb = 5.5
        etam = etam_mu * mu

        # log likelihood of data knowing theta
        z = exponential_model(z0, zinf, tc, t)
        log_likelihood = np.sum(norm.logpdf(y, loc=z, scale=sigma_z))
        tc_sim = surrogate.evaluate_relaxation([A0, v, mu, kb, etam])
        log_likelihood += norm.logpdf(tc, loc=tc_sim, scale=tc*sigma_tc)

        # theta knowing psi contribution
        p_etam_mu_phi = norm.pdf(etam_mu, loc=mu_etam_mu, scale=sig_etam_mu)
        log_likelihood += np.log(np.mean(p_etam_mu_phi / b))

        ks["logLikelihood"] = log_likelihood


    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.6
    e["Solver"]["Covariance Scaling"] = 0.04

    variables = [conf_etam_mu,
                 VarConfig(name="sigma_tc",
                           prior=UniformPrior(a=0.0, b=0.05)),
                 VarConfig(name="tc",
                           prior=UniformPrior(a=0.05, b=0.5)),
                 VarConfig(name="z0",
                           prior=UniformPrior(a=y[0]-0.2, b=y[0]+0.2)),
                 VarConfig(name="zinf",
                           prior=UniformPrior(a=1.0, b=1.2)),
                 VarConfig(name="sigma_z",
                           prior=UniformPrior(a=0.0, b=2.0))]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"

    k.run(e)

def run_experiment_fluctuation(k,
                               *,
                               surrogate: Surrogate,
                               phase_1_file: str,
                               phase_2_file: str,
                               nsamples: int,
                               res_name: str,
                               csv_ref: str):

    df = pd.read_csv(csv_ref)

    delta_h = df["delta_h"].to_numpy()
    p = df["p"].to_numpy()
    
    conf_A0   = comp_variables_dict['A0']
    conf_v   = comp_variables_dict['v']
    conf_mu  = comp_variables_dict['mu']
    conf_kb  = comp_variables_dict['kb']

    psi_samples = get_samples(phase_2_file)
    theta_samples = get_samples(phase_1_file)

    # samples of the posterior of hyperparameters (from phase 2)
    mu_A0   = psi_samples["mu_A0"]
    sig_A0  = psi_samples["sig_A0"]
    mu_v   = psi_samples["mu_v"]
    sig_v  = psi_samples["sig_v"]
    mu_mu  = psi_samples["mu_mu"]
    sig_mu = psi_samples["sig_mu"]
    mu_kb  = psi_samples["mu_kb"]
    sig_kb = psi_samples["sig_kb"]

    # samples from the posterior parameters of single level (from phase 1)
    A0_1   = theta_samples['A0']
    v_1   = theta_samples['v']
    mu_1 = theta_samples['mu']
    kb_1 = theta_samples['kb']

    # precompute bik
    b = np.zeros_like(mu_mu)

    p_A0_1 = conf_A0.prior.pdf(A0_1)
    p_v_1 = conf_v.prior.pdf(v_1)
    p_mu_1 = conf_mu.prior.pdf(mu_1)
    p_kb_1 = conf_kb.prior.pdf(kb_1)

    print("Preprocessing for fluctuation experiment:")
    for i in trange(len(b)):
        p_A0_1_phi = pdf_norm(A0_1, loc=mu_A0[i], scale=sig_A0[i])
        p_v_1_phi = pdf_truncnorm(v_1, a=0, b=1, loc=mu_v[i], scale=sig_v[i])
        p_mu_1_phi = pdf_norm(mu_1, loc=mu_mu[i], scale=sig_mu[i])
        p_kb_1_phi = pdf_truncnorm(kb_1, a=conf_kb.low(), b=conf_kb.high(), loc=mu_kb[i], scale=sig_kb[i])
        b[i] = np.mean(p_mu_1_phi * p_kb_1_phi / (p_mu_1 * p_kb_1))
        b[i] = max([1e-6, b[i]]) # TODO



    def model(ks):
        A0, v, mu, kb, sigma_FWHM, FWHM, sigma_q = ks["Parameters"]
        # A0 = 132.868
        # v = 0.65
        etam = 0.38 # arbitrary, not sensitive

        # use the same form as in Hochmut 1979
        q = FWHM_model(FWHM, delta_h)

        log_likelihood = np.sum(norm.logpdf(p, loc=q, scale=sigma_q))

        FWHM_sim = surrogate.evaluate_fluctuation([A0, v, mu, kb, etam])

        log_likelihood += norm.logpdf(FWHM, loc=FWHM_sim, scale=FWHM*sigma_FWHM)

        ks["logLikelihood"] = log_likelihood


    e = korali.Experiment()

    e["Problem"]["Type"] = "Bayesian/Custom"
    e["Problem"]["Likelihood Model"] = log_likelihood

    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.6
    e["Solver"]["Covariance Scaling"] = 0.04

    variables = [comp_variables_dict['A0'],
                 comp_variables_dict['v'],
                 comp_variables_dict['mu'],
                 comp_variables_dict['kb'],
                 VarConfig(name="sigma_FWHM",
                           prior=UniformPrior(a=0.0, b=0.5)),
                 VarConfig(name="FWHM",
                           prior=UniformPrior(a=100, b=200)),
                 VarConfig(name="sigma_q",
                           prior=UniformPrior(a=0.0, b=2.0))]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"

    k.run(e)



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('surr_dir', type=str, help="The directory that contains the trained surrogate state.")
    parser.add_argument('results_phase_1_dir', type=str, help="The results of the single-level parameters inference (phase 1)")
    parser.add_argument('results_phase_2_dir', type=str, help="The results of the hyper-parameters inference (phase 2)")
    parser.add_argument('--nsamples', type=int, default=10000, help="Number of samples.")
    parser.add_argument('--stretch-exp', type=str, nargs='+', default=[], help="Stretching experiment files.")
    parser.add_argument('--relax-exp', type=str, nargs='+', default=[], help="Relaxation experiment files.")
    parser.add_argument('--fluc-exp', type=str, nargs='+', default=[], help="Fluctuation experiment files.")
    parser.add_argument('--output-dir', type=str, default="results_phase_3_exp", help="The directory that will contain the results.")
    parser.add_argument('--cores', type=int, default=4, help="Number of cores to use.")
    args = parser.parse_args()

    surrogate = Surrogate(args.surr_dir)
    phase_2_file = os.path.join(args.results_phase_2_dir, 'latest')
    nsamples = args.nsamples

    k = korali.Engine()
    #k["Conduit"]["Type"] = "Concurrent"
    #k["Conduit"]["Concurrent Jobs"] = args.cores
    k["Conduit"]["Type"] = "Sequential"

    run_experiment_equilibrium(k,
                               surrogate=surrogate,
                               phase_1_file=os.path.join(args.results_phase_1_dir, 'equilibrium', 'latest'),
                               phase_2_file=phase_2_file,
                               nsamples=nsamples,
                               res_name=os.path.join(args.output_dir, 'equilibrium'))

    for i, f in enumerate(args.stretch_exp):
        run_experiment_stretching(k,
                                  surrogate=surrogate,
                                  phase_1_file=os.path.join(args.results_phase_1_dir, f'stretch_{i}', 'latest'),
                                  phase_2_file=phase_2_file,
                                  nsamples=nsamples,
                                  res_name=os.path.join(args.output_dir, f'stretch_{i}'),
                                  csv_ref=f)

    for i, f in enumerate(args.relax_exp):
        run_experiment_relaxation(k,
                                  surrogate=surrogate,
                                  phase_1_file=os.path.join(args.results_phase_1_dir, f'relax_{i}', 'latest'),
                                  phase_2_file=phase_2_file,
                                  nsamples=args.nsamples,
                                  res_name=os.path.join(args.output_dir, f"relax_{i}"),
                                  csv_ref=f)
    for i, f in enumerate(args.fluc_exp):
        run_experiment_fluctuation(k,
                                   surrogate=surrogate,
                                   phase_1_file=os.path.join(args.results_phase_1_dir, 'fluctuation', 'latest'),
                                   phase_2_file=phase_2_file,
                                   nsamples=nsamples,
                                   res_name=os.path.join(args.output_dir, 'fluctuation'),
                                   csv_ref=f)

#!/usr/bin/env python

import korali
import numpy as np
import os
import pandas as pd
from scipy.stats import norm
import sys

from common import exponential_model
from common import FWHM_model

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (VarConfig,
                   UniformPrior,
                   RatioUniformPrior,
                   comp_variables_dict)

sys.path.insert(0, os.path.join(here, "..", "surrogate"))
sys.path.insert(0, os.path.join(here, "..", "surrogate", 'nn_surrogate')) # beacause of pickle

from nn_surrogate import Surrogate
from mpi4py import MPI


def run_experiment_equilibrium(k, *,
                               surrogate: Surrogate,
                               nsamples: int,
                               res_name: str,
                               D_ref:    float=7.82,
                               hmin_ref: float=0.81,
                               hmax_ref: float=2.58):

    def model(sample):
        A0, v, sigma_D, sigma_hmin, sigma_hmax = sample['Parameters']

        mu = 4.5 # arbitrary, not sensitive
        kb = 2.4 # arbitrary, not sensitive
        etam = 0.38 # arbitrary, not sensitive

        D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v])
        y = [D, hmin, hmax]

        sample["Reference Evaluations"] = y
        # sample["Standard Deviation"] = [sigma * val for val in y]
        sample["Standard Deviation"] = [sigma_D, sigma_hmin, sigma_hmax]

    e = korali.Experiment()
    
    #e["Random Seed"] = 12345678
    e["Problem"]["Type"] = "Bayesian/Reference"
    e["Problem"]["Likelihood Model"] = "Normal"
    e["Problem"]["Reference Data"] = [D_ref, hmin_ref, hmax_ref]
    e["Problem"]["Computational Model"] = model


    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.3
    e["Solver"]["Covariance Scaling"] = 0.08

    # e["Solver"]["Type"] = "Sampler/Nested"
    # e["Solver"]["Resampling Method"] = "Multi Ellipse"
    # e["Solver"]["Number Live Points"] = nsamples

    variables = [comp_variables_dict['A0'],
                 comp_variables_dict['v'],
                 comp_variables_dict['sigma_D'],
                 comp_variables_dict['sigma_hmin'],
                 comp_variables_dict['sigma_hmax']]

    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"
    # e["Console Output"]["Frequency"] = 50
    # e["File Output"]["Frequency"] = 500
    k.setMPIComm(MPI.COMM_WORLD)
    k.run(e)

def run_experiment_stretching(k, *,
                              surrogate: Surrogate,
                              nsamples: int,
                              res_name: str,
                              csv_ref: str):

    df = pd.read_csv(csv_ref)

    Fext = df["Fext"].tolist()
    D0_ref = df["D0"].to_numpy()
    D1_ref = df["D1"].to_numpy()

    def model(sample):
        v, mu, sigma_Dax, sigma_Dtr = sample["Parameters"]

        #A0 = 132.868
        kb = 2.4
        etam = 0.38
        
        D0, D1 = surrogate.evaluate_stretching([v, mu], Fext)
        D0 = np.array(D0)
        D1 = np.array(D1)

        sample["Reference Evaluations"] = D0.tolist() + D1.tolist()
        sample["Standard Deviation"] = [sigma_Dax] * len(D0) + [sigma_Dtr] * len(D1)

    e = korali.Experiment()

    #e["Random Seed"] = 12345678
    e["Problem"]["Type"] = "Bayesian/Reference"
    e["Problem"]["Likelihood Model"] = "Normal"
    e["Problem"]["Reference Data"] = D0_ref.tolist() + D1_ref.tolist()
    e["Problem"]["Computational Model"] = model


    e["Solver"]["Type"] = "Sampler/TMCMC"
    e["Solver"]["Population Size"] = nsamples
    e["Solver"]["Target Coefficient Of Variation"] = 0.3
    e["Solver"]["Covariance Scaling"] = 0.08

    # e["Solver"]["Type"] = "Sampler/Nested"
    # e["Solver"]["Resampling Method"] = "Multi Ellipse"
    # e["Solver"]["Number Live Points"] = nsamples

    variables = [comp_variables_dict['v'],
                 comp_variables_dict['mu'],
                 comp_variables_dict['sigma_Dax'],
                 comp_variables_dict['sigma_Dtr']]


    for i, var in enumerate(variables):
        var.configure_korali(e, i)

    e["File Output"]["Path"] = res_name
    e["Console Output"]["Verbosity"] = "Detailed"
    # e["Console Output"]["Frequency"] = 50
    # e["File Output"]["Frequency"] = 500
    k.setMPIComm(MPI.COMM_WORLD)
    k.run(e)


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Compute posterior distributions for all experiments using the NN surrogate.')
    parser.add_argument('base_dir', type=str, help="The directory that contains the trained states of the NN.")
    parser.add_argument('--nsamples', type=int, default=2000, help="Number of samples.")
    parser.add_argument('--stretch-exp', type=str, nargs='+', default=[], help="Stretching experiment files.")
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

    run_experiment_equilibrium(k,
                               surrogate=surrogate,
                               nsamples=args.nsamples,
                               res_name=os.path.join(output_dir, "equilibrium"))
    
    for i, f in enumerate(args.stretch_exp):
        run_experiment_stretching(k,
                                  surrogate=surrogate,
                                  nsamples=args.nsamples,
                                  res_name=os.path.join(output_dir, f"stretch_{i}"),
                                  csv_ref=f)
    
    #for i, f in enumerate(args.stretch_exp):
    #    if i==1:
    #        run_experiment_stretching(k,
    #                                  surrogate=surrogate,
    #                                  nsamples=args.nsamples,
    #                                  res_name=os.path.join(output_dir, f"stretch_{i}"),
    #                                  csv_ref=f)


if __name__ == "__main__":
    main(sys.argv[1:])

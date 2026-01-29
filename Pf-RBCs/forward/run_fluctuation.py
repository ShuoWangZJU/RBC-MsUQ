#!/usr/bin/env python

import numpy as np
import os
import pandas as pd
import sys
from scipy.stats import norm

try:
    from tqdm import trange
except(ImportError):
    print("tqdm module not found, install it to see a progress bar during preprocessing.")
    trange = range

here = os.path.dirname(os.path.realpath(__file__))

#sys.path.insert(0, os.path.join(here, "..", "surrogate"))
#sys.path.insert(0, os.path.join(here, "..", "surrogate", "nn_surrogate")) # because of pickle
sys.path.insert(0, os.path.join(here, "..", "inference"))

# from nn_surrogate import Surrogate
from common import FWHM_model

def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Forward propagation on equilibrium shape.')
    # parser.add_argument('surr_dir', type=str, help="The directory containing the trained surrogate state.")
    parser.add_argument('samples_file', type=str, help="The posterior distribution of the parameters (csv file, see korali_to_csv.py).")
    parser.add_argument('--output-csv', type=str, default="forward_fl.csv", help="The output file containing the pdfs of FWHM.")
    args = parser.parse_args(argv)

    # surrogate = Surrogate(args.surr_dir)
    df = pd.read_csv(args.samples_file)
    all_FWHM    = df['FWHM'].to_numpy()
    all_sig_p = df['sigma_p'].to_numpy()

    #all_A0   = df['A0'].to_numpy()
    #all_v   = df['v'].to_numpy()
    #all_mu = df['mu'].to_numpy()
    #all_kb = df['kb'].to_numpy()
    #all_sig = df['sigma'].to_numpy()

    #nsamples = len(all_mu)
    #all_FWHM = np.zeros(nsamples)
    nsamples = len(all_FWHM)
    
    nh = 200
    h = np.linspace(-200, 200, nh)
    
    all_q = np.zeros((nh, nsamples))

    print(f"Evaluate fluctuation from samples {args.samples_file}")
    for i in trange(nsamples):
        #A0 = 132.868
        #v = 0.64
        ##A0 = all_A0[i]
        ##v = all_v[i]
        #mu = all_mu[i] # arbitrary
        #kb = all_kb[i]
        #etam = 3.8 # arbitrary
        #
        #FWHM = surrogate.evaluate_fluctuation([A0, v, mu, kb])
        #all_FWHM[i] = FWHM
        
        FWHM = all_FWHM[i]
        q = FWHM_model(FWHM=FWHM, delta_h = h)
        all_q[:,i] = q

    # compute confidence intervals:
    # discretize the axis, compute CDF and invert at percentiles
    n = 1000
    y_q = np.linspace(0, 1.5 * np.max(all_q), n)
    cdf_q = np.zeros((nh, n))

    print("Computing CDF on a grid:")
    for i in trange(n):
        cdf_q[:,i] = np.sum(norm.cdf(y_q[i], loc=all_q, scale=all_sig_p[np.newaxis,:]), axis=1) / nsamples

    credible_intervals = [0.50, 0.75, 0.90, 0.99]
    quantiles = []
    for c in credible_intervals:
        qq = (1-c)/2
        quantiles += [qq, 1-qq]

    data = {}
    data["h"] = h

    for qq in quantiles:
        qq_q = y_q[np.argmin(np.abs(cdf_q - qq), axis=1)]
        data[f"q_qq_{qq:.3}"] = qq_q

    data["q_mean"] = np.mean(all_q, axis=1)

    pd.DataFrame(data).to_csv(args.output_csv, index=False)
    #all_sigFWHM = all_FWHM * all_sig
    #
    ## compute pdf of each measurement on discrete axis
    #n = 200
    #ns = 3
    #
    #muFWHM = np.mean(all_FWHM)
    #dFWHM = ns * (np.std(all_FWHM) + np.mean(all_sigFWHM))
    #
    #yFWHM = np.linspace(muFWHM - dFWHM, muFWHM + dFWHM, n)
    #
    #pdf_FWHM = np.sum( [norm.pdf(y_, loc=all_FWHM, scale=all_sigFWHM) for y_ in yFWHM], axis=1 ) / nsamples
    #
    #
    #df = pd.DataFrame({"FWHM": yFWHM,
    #                   "pdf_FWHM": pdf_FWHM})
    #df.to_csv(args.output_csv, index=False)



if __name__ == "__main__":
    main(sys.argv[1:])

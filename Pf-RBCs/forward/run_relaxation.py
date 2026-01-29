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

sys.path.insert(0, os.path.join(here, "..", "surrogate"))
sys.path.insert(0, os.path.join(here, "..", "surrogate", "nn_surrogate")) # because of pickle

from nn_surrogate import Surrogate

def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Forward propagation on equilibrium shape.')
    parser.add_argument('surr_dir', type=str, help="The directory containing the trained surrogate state.")
    parser.add_argument('samples_file', type=str, help="The posterior distribution of the parameters (csv file, see korali_to_csv.py).")
    parser.add_argument('--output-csv', type=str, default="forward_rel.csv", help="The output file containing the pdfs of tc.")
    args = parser.parse_args(argv)

    surrogate = Surrogate(args.surr_dir)
    df = pd.read_csv(args.samples_file)

    all_mu = df['mu'].to_numpy()
    all_etam = df['etam'].to_numpy()
    all_sig = df['sigma_tc'].to_numpy()

    nsamples = len(all_etam)
    all_tc = np.zeros(nsamples)
    
    print(f"Evaluate stretching from samples {args.samples_file}")
    for i in trange(nsamples):
        #A0 = all_A0[i]
        #v = all_v[i]
        mu = all_mu[i]
        etam = all_etam[i]
        #kb = all_kb[i]
        #etam_mu = all_etam_mu[i]
        #etam = etam_mu * mu

        tc = surrogate.evaluate_relaxation([mu, etam])
        all_tc[i] = tc

    all_sigtc = all_sig
    
    # compute pdf of each measurement on discrete axis
    n = 200
    ns = 3

    mutc = np.mean(all_tc)
    dtc = ns * (np.std(all_tc) + np.mean(all_sigtc))

    ytc = np.linspace(mutc - dtc, mutc + dtc, n)

    pdf_tc = np.sum( [norm.pdf(y_, loc=all_tc, scale=all_sigtc) for y_ in ytc], axis=1 ) / nsamples


    df = pd.DataFrame({"tc": ytc,
                       "pdf_tc": pdf_tc})
    df.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main(sys.argv[1:])

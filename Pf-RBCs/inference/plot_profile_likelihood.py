#!/usr/bin/env python

import argparse
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binned_statistic
import pandas as pd

from utils import get_samples


def plot(korali_file: str,
         key: str,
         nbins: int=40):
    samples = get_samples(korali_file, extract_likelihood=True)

    log_likelihood = samples['log_likelihood']

    if not key in samples and  key == 'etam':
        etam = samples['etam_mu'] * 45.0
        values = etam
    else:
        values = samples[key]

    fig, axsamples = plt.subplots()
    axprofile = axsamples.twinx()

    # plot raw samples
    if key == 'A0':
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black',range=(75.0,160))
    elif key == 'v':
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black',range=(0.55,1.00))
    elif key == 'mu':
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black',range=(1.0,100.0))
    elif key == 'kb':
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black',range=(1.0,10.0))
    elif key == 'etam':
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black',range=(5,40.0))
    else:
        axsamples.hist(values, bins=nbins, density=True,facecolor='deepskyblue',histtype='barstacked',edgecolor='black')
    axsamples.set_xlabel(key)
    axsamples.set_ylabel(f"p(key)")

    # plot profile likelihood
    #color = 'tab:red'
    #statistic, bin_edges, _ = binned_statistic(x=values,
    #                                           values=log_likelihood,
    #                                           statistic='max',
    #                                           bins=nbins)
    #
    #x = (bin_edges[1:] + bin_edges[:-1]) / 2
    #axprofile.plot(x, statistic, color=color)
    #axprofile.set_ylabel(r"$\log{L}$")
    #axprofile.tick_params(axis='y', labelcolor=color)
    
    for fout in args.out:
        df = pd.DataFrame(samples)
        df.to_csv(args.out, index=False)

    plt.show()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('korali_file', type=str, help="The samples produced by korali.")
    parser.add_argument('var_name', type=str, help="The variable name to plot.")
    parser.add_argument('--out', type=str, nargs='+', default=[], help="The csv file(s) containing the posterior distribution.")
    args = parser.parse_args()

    plot(korali_file=args.korali_file,
         key=args.var_name)

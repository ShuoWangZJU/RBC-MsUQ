#!/usr/bin/env python

import argparse
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib as mpl
import numpy as np
from scipy.stats import binned_statistic
import pandas as pd

from utils import get_samples

mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'

del mpl.font_manager.weight_dict['roman']
mpl.font_manager._rebuild()


def plot(korali_file: str,
         nbins: int=30):
    samples = get_samples(korali_file, extract_likelihood=True)

    log_likelihood = samples['log_likelihood']
    
    key = ['A0','v','mu','kb','etam']

    # plot raw samples
    fig, axes = plt.subplots(nrows=1,
                             ncols=5,
                             figsize=(20, 4),
                             gridspec_kw = {'wspace':0, 'hspace':0})

    #axprofile = axsamples.twinx()
    for i, axsamples in enumerate(axes):
        if not key[i] in samples and  key[i] == 'etam':
            etam = samples['etam_mu'] * 5.0
            values = etam
        else:
            values = samples[key[i]]
        
        if key[i] == 'A0':
            axsamples.hist(values, bins=nbins, density=True,facecolor='lightskyblue',histtype='barstacked',edgecolor='black',range=(75.0,185))
        elif key[i] == 'v':
            axsamples.hist(values, bins=nbins, density=True,facecolor='lightskyblue',histtype='barstacked',edgecolor='black',range=(0.55,1.00))
        elif key[i] == 'mu':
            axsamples.hist(values, bins=nbins, density=True,facecolor='lightskyblue',histtype='barstacked',edgecolor='black',range=(1.0,15.0))
        elif key[i] == 'kb':
            axsamples.hist(values, bins=nbins, density=True,facecolor='lightskyblue',histtype='barstacked',edgecolor='black',range=(1.0,10.0))
        elif key[i] == 'etam':
            axsamples.hist(values, bins=nbins, density=True,facecolor='lightskyblue',histtype='barstacked',edgecolor='black',range=(0.1,2.0))
        
        axsamples.set_xlabel(key[i])
        #axsamples.set_ylabel(f"p(key)")
        axsamples.set_yticklabels([])
        axsamples.get_yaxis().set_visible(False)
        axsamples.tick_params(which='major',labelsize = 12, length=6, width=1)
    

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
    parser.add_argument('--out', type=str, nargs='+', default=[], help="The csv file(s) containing the posterior distribution.")
    args = parser.parse_args()

    plot(korali_file=args.korali_file)

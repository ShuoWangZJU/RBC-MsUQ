#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import matplotlib.ticker as ticker
import matplotlib as mpl
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'


def plot(csv: str):

    df = pd.read_csv(csv)

    ytc = df["tc"].to_numpy()
    pdf_tc = df["pdf_tc"].to_numpy()


    # experiment data
    mutcexp = 0.375

    fig, axes = plt.subplots(ncols=1, nrows=1)
    ax = axes

    cs=5
    fmt_exp='ok'
    kw_pdf={'alpha': 0.5}

    ax.fill_between(ytc, pdf_tc, **kw_pdf)
    ax.errorbar(x=[mutcexp], y=[np.max(pdf_tc)/2],
                xerr=None, yerr=None,
                fmt=fmt_exp, capsize=cs)
    ax.set_ylim(0,)
    # ax.set_xlabel(r'$tc [s]$')
    ax.set_yticklabels([])
    ax.get_yaxis().set_visible(False)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.tick_params(which='major',labelsize = 20, length=10, width=1, direction='in')
    
    out = args.out
    if out is not None:
        plt.savefig(out,dpi=300)
    plt.show()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Plot forward propagation of equilibrium.')
    parser.add_argument('csv', type=str, help="The csv file containing the propagation statistics.")
    parser.add_argument('--out', type=str, default=None, help="Save fig to file.")
    args = parser.parse_args()

    plot(args.csv)

#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

import matplotlib.ticker as ticker
import matplotlib as mpl
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'

del mpl.font_manager.weight_dict['roman']
mpl.font_manager._rebuild()

def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description='Plot forward propagation of fluctuation.')
    parser.add_argument('stats', type=str, help="The csv file containing the propagation statistics.")
    parser.add_argument('--exp', type=str, nargs='+', default=[], help="The csv file(s) containing the experimental data.")
    parser.add_argument('--out', type=str, default=None, help="Save fig to file.")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.stats)

    h = df['h'].to_numpy()
    p = df['q_mean'].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(h, p, '--k', linewidth = 2.5)

    color = 'cornflowerblue'
    alpha = 0.15

    credible_intervals = [0.50, 0.75, 0.90, 0.99]
    for c in credible_intervals:
        qm = (1-c)/2
        qp = 1 - qm
        pp = df[f"q_qq_{qp:.3}"].to_numpy()
        pm = df[f"q_qq_{qm:.3}"].to_numpy()

        ax.fill_between(h, pm, pp, alpha=alpha, color=color)

    for fexp in args.exp:
        df = pd.read_csv(fexp)
        delta_h = df['delta_h'].to_numpy()
        p = df['p'].to_numpy()

        ax.plot(delta_h, p, '-r', linewidth = 2.5)

    ax.set_xlim(-250,250)
    # ax.set_xlabel(r"$\Delta h [nm]$")
    ax.set_ylabel(r"$p$")
    ax.set_yticklabels([])
    ax.get_yaxis().set_visible(False)
    ax.tick_params(which='major',labelsize = 20, length=10, width=1, direction='in')
    
    out = args.out
    if out is not None:
        plt.savefig(out,dpi=300)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
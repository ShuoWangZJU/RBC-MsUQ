#!/usr/bin/env python

import matplotlib.pyplot as plt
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
    parser = argparse.ArgumentParser(description='Plot forward propagation of stretching.')
    parser.add_argument('stats', type=str, help="The csv file containing the propagation statistics.")
    parser.add_argument('--exp', type=str, nargs='+', default=[], help="The csv file(s) containing the experimental data.")
    parser.add_argument('--out', type=str, default=None, help="Save fig to file.")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.stats)

    Fext = df['Fext'].to_numpy()
    D0 = df['D0_mean'].to_numpy()
    D1 = df['D1_mean'].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(Fext, D0, '--k', linewidth = 2.5)
    ax.plot(Fext, D1, '--k', linewidth = 2.5)

    color = 'cornflowerblue'
    alpha = 0.15

    credible_intervals = [0.50, 0.75, 0.90, 0.99]
    for c in credible_intervals:
        qm = (1-c)/2
        qp = 1 - qm
        D0p = df[f"D0_q_{qp:.3}"].to_numpy()
        D0m = df[f"D0_q_{qm:.3}"].to_numpy()

        ax.fill_between(Fext, D0m, D0p, alpha=alpha, color=color)

        D1p = df[f"D1_q_{qp:.3}"].to_numpy()
        D1m = df[f"D1_q_{qm:.3}"].to_numpy()

        ax.fill_between(Fext, D1m, D1p, alpha=alpha, color=color)

    for fexp in args.exp:
        df = pd.read_csv(fexp)
        Fext = df['Fext'].to_numpy()
        D0 = df['D0'].to_numpy()
        D1 = df['D1'].to_numpy()

        ax.plot(Fext, D0, 'ok')
        ax.plot(Fext, D1, 'ok')

    ax.set_xlim(0, 200)
    # ax.set_xlabel(r"$F_{ext} [pN]$")
    # ax.set_ylabel(r"$D [\mu m]$")
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.4))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(40))
    ax.tick_params(which='major',labelsize = 20, length=10, width=1, direction='in')
    
    out = args.out
    if out is not None:
        plt.savefig(out,dpi=300)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])

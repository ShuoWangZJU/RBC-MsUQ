#!/usr/bin/env python

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib as mpl
import numpy as np
import os
import pandas as pd
import sys

#mpl.rcParams['font.family'] = 'Times New Roman'
#mpl.rcParams['mathtext.fontset'] = 'custom'
#mpl.rcParams['mathtext.rm'] = 'Times New Roman'
#mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'

del mpl.font_manager.weight_dict['roman']
mpl.font_manager._rebuild()

def plot(csv_fname: str):
    df = pd.read_csv(csv_fname)
    var_names = df['variables']

    nFext = (len(df.columns) - 6) // 2 # 6: variables,D,hmin,hmax,tc,FWHM; 2: D0, D1
    Fext = np.linspace(0, 200, nFext)

    obsnames = [r"$D$", r"$h_{min}$", r"$h_{max}$", r"$t_c$", r"$FWHM$", r"$D_0/D$", r"$D_1/D$"]
    #varnames = [r"$A_\rm{0} \rm{(\mu m_2)}$", r"$\it{v}$", r"\mu \rm{(\mu N/m)}", r"$k_{\rm{b}} \rm{(10^{-19}J)}$", r"$\eta _{\rm{m}}\rm{/}\it{\mu} \rm{(s)}$"]
    #varnames = [r"$A_\rm{0}$", r"$\it{v}$", r"\mu", r"$k_{\rm{b}}$", r"$\eta_{\rm{m}}"]
    varnames = [r"$A_0$", r"$v$", r"$\mu$", r"$k_b$", r"$\eta_m$"]

    nobs = len(obsnames)
    nvars = len(varnames)

    n0 = 5 # D, hmin, hmax, tc, FWHM

    S1s = np.zeros((n0 + 2*nFext, nvars))

    S1s[0,:] = df["D"]
    S1s[1,:] = df["hmin"]
    S1s[2,:] = df["hmax"]
    S1s[3,:] = df["tc"]
    S1s[4,:] = df["FWHM"]

    for j in range(nFext):
        S1s[n0+j      ,:] = df[f"D0_{j}"]
        S1s[n0+j+nFext,:] = df[f"D1_{j}"]

    colors = ['cyan', 'skyblue', 'lightsalmon', 'lightgreen', 'plum']
    fig, axes = plt.subplots(nrows=1,
                             ncols=n0,
                             figsize=(15, 4),
                             sharey='col',
                             gridspec_kw = {'wspace':0, 'hspace':0})

        
    for i, ax in enumerate(axes):
        if i == 0:
            ax.set_ylabel("First-order Sobol index")
        else:
            ax.set_yticklabels([])
            ax.spines['left'].set_visible(False)
            ax.get_yaxis().set_visible(False)
        if i < n0-1:
            ax.spines['right'].set_visible(False)
        ax.set_ylim(0, 1)
        ax.set_title(obsnames[i])
        
        ax.bar(x=range(nvars), height=S1s[i, :],color=colors,alpha=0.5)
        ax.set_xticks(range(nvars))
        ax.set_xticklabels(varnames)

    plt.show()

    fig, axes = plt.subplots(nrows=1,
                             ncols=2,
                             figsize=(15, 4),
                             sharey='col',
                             gridspec_kw = {'wspace':0, 'hspace':0})
    for i, ax in enumerate(axes):
        if i == 0:
            ax.set_ylabel("First-order Sobol index")
        else:
            ax.set_yticklabels([])
            #ax.spines['left'].set_visible(False)
            ax.get_yaxis().set_visible(False)
        start = n0 + i * nFext
        end = start + nFext
        for j in range(nvars):
            ax.fill_between(Fext, 0, S1s[start:end,j], label=varnames[j],color=colors[j],alpha=0.4)
        ax.set_xlabel(r"$F_{ext}$")
        ax.set_xlim(0,200)
        ax.set_ylim(0,1.0)
        ax.minorticks_on()
        ax.xaxis.set_major_locator(ticker.MultipleLocator(40.0))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(20.0))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1000.0))
        if i == 1:
            ax.legend(prop={'size':12})
    
    plt.show()





def main(argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=str, help="The file output by the sensitivity analysis")
    args = parser.parse_args()
    plot(args.csv)

#main()


if __name__ == '__main__':
    main(sys.argv[1:])
#!/usr/bin/env python

import argparse
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
import numpy as np
from scipy.stats import binned_statistic
import pandas as pd
import seaborn as sns
import os
import sys

from utils import get_samples

mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'

del mpl.font_manager.weight_dict['roman']
mpl.font_manager._rebuild()

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (comp_variables_dict)
#from prior_posterior import (comp_variables_dict)


def plot(korali_file: str,
         nbins: int=30,
         nbins_big: int=100):
    samples = get_samples(korali_file, extract_likelihood=True)
    
    Nvalue=len(samples)-1
    log_likelihood = samples['log_likelihood']
    
    key = list(samples.keys())
    key.pop() # remove log_likelihood
    
    ########################### set range ###############################
    var_range = {}
    # key_all = ['A0','v','mu','kb','etam','sigma_D','sigma_hmin','sigma_hmax','sigma_Dax','sigma_Dtr','sigma_FWHM','sigma_p','sigma_tc','sigma_z']
    # conf_A0  = comp_variables_dict["A0"]
    # conf_v  = comp_variables_dict["v"]
    # conf_mu = comp_variables_dict["mu"]
    # conf_kb  = comp_variables_dict["kb"]
    # conf_etam = comp_variables_dict["etam"]
    # conf_sigma_D  = comp_variables_dict['sigma_D']
    # conf_sigma_hmin  = comp_variables_dict['sigma_hmin']
    # conf_sigma_hmax  = comp_variables_dict['sigma_hmax']
    # conf_sigma_Dax  = comp_variables_dict['sigma_Dax']
    # conf_sigma_Dtr  = comp_variables_dict['sigma_Dtr']
    conf=[]
    for i in range(len(key)):
        conf.append(comp_variables_dict[key[i]])
    
    #var_range['A0'] = [75.0,185]
    #var_range['v'] = [0.55,1.00]
    #var_range['mu'] = [1.0,15.0]
    #var_range['kb'] = [1.0,10.0]
    #var_range['etam'] = [0.1,2.0]
    ## equilibrium
    #var_range['sigma_D'] = [0.1,1.5]
    #var_range['sigma_hmin'] = [0.1,0.5]
    #var_range['sigma_hmax'] = [0.1,1.0]
    ## stretching
    #var_range['sigma_Dax'] = [0.0,1.0]
    #var_range['sigma_Dtr'] = [0.0,1.0]
    
    
    ########################### set color ###############################
    color_below = [(0,'#FFFFFF'),(1,'#4169E1')] #from white to RoyalBlue
    cmap_below = LinearSegmentedColormap.from_list('light_blue', color_below)
    
    ########################### set size ###########################
    subfig_width = 1
    subfig_height = 1
    ratio_spare = 1.5
    figsize_width = Nvalue * subfig_width * ratio_spare
    figsize_height = Nvalue * subfig_height * ratio_spare
    
    ########################### plot raw samples ###########################
    fig, axes = plt.subplots(nrows=Nvalue,
                             ncols=Nvalue,
                             figsize=(figsize_width, figsize_height),
                             gridspec_kw = {'wspace':0.1, 'hspace':0.1})
    axe = axes.ravel()
    #axprofile = axsamples.twinx()
    for i, axsamples in enumerate(axe):
        j = i%Nvalue #column
        k = i//Nvalue #row
        xlow = conf[j].low()
        xhigh = conf[j].high()
        ylow = conf[k].low()
        yhigh = conf[k].high()
        if j == k: #
            values = samples[key[j]]
            #axsamples.hist(values, bins=nbins, density=True,facecolor='white',histtype='barstacked',edgecolor='black',range=(var_range[key[j]][0],var_range[key[j]][1]))
            axsamples.hist(values, bins=nbins, density=True,facecolor='white',histtype='barstacked',edgecolor='black',range=(xlow,xhigh))
            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
            axsamples.set_xlim(xlow,xhigh)
        elif j < k:
            values_x = samples[key[j]]
            values_y = samples[key[k]]
            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
            #axsamples.set_ylim(var_range[key[k]][0],var_range[key[k]][1])
            sns.kdeplot(x=values_x,y=values_y,cmap=cmap_below,fill=True,levels=10,common_norm=True,ax=axsamples)
            #axsamples.hist2d(values_x,values_y,bins=(nbins_big,nbins_big),cmap='Greys',clim=(0,7))
            axsamples.set_xlim(xlow,xhigh)
            axsamples.set_ylim(ylow,yhigh)
        else:
            values_x = samples[key[j]]
            values_y = samples[key[k]]
            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
            #axsamples.set_ylim(var_range[key[k]][0],var_range[key[k]][1])
            axsamples.set_xlim(xlow,xhigh)
            axsamples.set_ylim(ylow,yhigh)
            axsamples.scatter(values_x,values_y,s=3,c=log_likelihood,cmap='coolwarm')
            #axsamples.gca()
        
        
        #if j == 0:
        #    axsamples.set_ylabel(key[k])
        #if k == 0:
        #    axsamples.set_title(key[j])
        #axsamples.set_ylabel(f"p(key)")
        #axsamples.set_yticklabels([])
        axsamples.get_xaxis().set_visible(False)
        axsamples.get_yaxis().set_visible(False)
        #axsamples.get_yaxis().set_visible(False)
        #axsamples.tick_params(which='major',labelsize = 12, length=6, width=1)
    
    
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    out = args.out
    if out is not None:
        plt.savefig(out,dpi=300)
    plt.show()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('korali_file', type=str, help="The samples produced by korali.")
    parser.add_argument('--out', type=str, default=None, help="Save fig to file.")
    args = parser.parse_args()

    plot(korali_file=args.korali_file)

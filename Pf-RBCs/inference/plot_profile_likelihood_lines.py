#!/usr/bin/env python

import argparse
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl
import numpy as np
from scipy.stats import binned_statistic
from collections import OrderedDict
import pandas as pd
import seaborn as sns
import os
import sys

from utils import get_samples

mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'

del mpl.font_manager.weight_dict['roman']
mpl.font_manager._rebuild()

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (comp_variables_dict)
#from prior_posterior import (comp_variables_dict)


def plot(nbins: int=30,
         nbins_big: int=100):
    korali_file=['.\\results_phase_1_1\\equilibrium\\latest',
                 '.\\results_phase_1_1\\stretch_0\\latest',
                 '.\\results_phase_2_1\\fluctuation\\latest',
                 '.\\results_phase_2_1\\relaxation\\latest',
                 '.\\results_phase_1_3\\latest',
                 '.\\results_phase_2_3\\latest']
    order_line = [1,2,4,5,3,6]
    color_line = ['green','black','goldenrod','plum','orangered','royalblue']
    label_line = ['Equilibrium','Stretching','Fluctuation','Relaxation','Stage I','Stage II']
    #t1 = (0,(5,3))
    t1 = '--'
    t2 = '-'
    type_line = [t1,t1,t1,t1,t2,t2]
    a1 = 0.7
    a2 = 1.0
    alpha_line = [a1,a1,a1,a1,a2,a2]
    w1 = 2.5
    w2 = 3.5
    width_line = [w1,w1,w1,w1,w2,w2]
    samples=[]
    key = []
    for i in range(len(korali_file)):
        samples.append(get_samples(korali_file[i], extract_likelihood=True))
        key.append(list(samples[i].keys()))
        key[i].pop() # remove log_likelihood
    
    Nvalue=5
    
    key_plot=['A0','v','mu','kb','etam']
    
    ########################### set range ###############################
    #var_range = {}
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
    for i in range(len(key_plot)):
        conf.append(comp_variables_dict[key_plot[i]])
    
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
    subfig_width = 2.5
    subfig_height = 3
    ratio_spare = 1.5
    figsize_width = Nvalue * subfig_width * ratio_spare
    figsize_height = subfig_height * ratio_spare
    
    ########################### plot raw samples ###########################
    fig, axes = plt.subplots(nrows=1,
                             ncols=Nvalue,
                             figsize=(figsize_width, figsize_height),
                             gridspec_kw = {'wspace':0.1, 'hspace':0.1})
    # axe = axes.ravel()
    #axprofile = axsamples.twinx()
    orders = []
    lines = []
    labels = []
    for i, axsamples in enumerate(axes):
        xlow = conf[i].low()
        xhigh = conf[i].high()
        for j in range(len(korali_file)):
            for k in range(len(key[j])):
                if key[j][k] == key_plot[i]:
                    data=samples[j][key_plot[i]]
                    axsamples.set_xlim(xlow,xhigh)
                    sns.kdeplot(data,color=color_line[j],bw_adjust=2,cut=20,label=label_line[j],ax=axsamples)
                    axsamples.lines[-1].set_linestyle(type_line[j])
                    axsamples.lines[-1].set_alpha(alpha_line[j])
                    axsamples.lines[-1].set_linewidth(width_line[j])
                    axlines, axlabels = axsamples.get_legend_handles_labels()
                    lines.extend(axlines)
                    labels.extend(axlabels)
        
#        j = i%Nvalue #column
#        k = i//Nvalue #row
#        xlow = conf[j].low()
#        xhigh = conf[j].high()
#        ylow = conf[k].low()
#        yhigh = conf[k].high()
#        if j == k: #
#            values = samples[key[j]]
#            #axsamples.hist(values, bins=nbins, density=True,facecolor='white',histtype='barstacked',edgecolor='black',range=(var_range[key[j]][0],var_range[key[j]][1]))
#            axsamples.hist(values, bins=nbins, density=True,facecolor='white',histtype='barstacked',edgecolor='black',range=(xlow,xhigh))
#            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
#            axsamples.set_xlim(xlow,xhigh)
#        elif j < k:
#            values_x = samples[key[j]]
#            values_y = samples[key[k]]
#            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
#            #axsamples.set_ylim(var_range[key[k]][0],var_range[key[k]][1])
#            sns.kdeplot(x=values_x,y=values_y,cmap=cmap_below,fill=True,levels=10,common_norm=True,ax=axsamples)
#            #axsamples.hist2d(values_x,values_y,bins=(nbins_big,nbins_big),cmap='Greys',clim=(0,7))
#            axsamples.set_xlim(xlow,xhigh)
#            axsamples.set_ylim(ylow,yhigh)
#        else:
#            values_x = samples[key[j]]
#            values_y = samples[key[k]]
#            #axsamples.set_xlim(var_range[key[j]][0],var_range[key[j]][1])
#            #axsamples.set_ylim(var_range[key[k]][0],var_range[key[k]][1])
#            axsamples.set_xlim(xlow,xhigh)
#            axsamples.set_ylim(ylow,yhigh)
#            axsamples.scatter(values_x,values_y,s=3,c=log_likelihood,cmap='coolwarm')
#            #axsamples.gca()
        
        
        #if j == 0:
        #    axsamples.set_ylabel(key[k])
        #if k == 0:
        #    axsamples.set_title(key[j])
        #axsamples.set_ylabel()
        #axsamples.set_yticks([])
        #axsamples.set_yticklabels([])
        #axsamples.get_xaxis().set_visible(False)
        axsamples.get_yaxis().set_visible(False)
        #axsamples.get_yaxis().set_visible(False)
        axsamples.tick_params(which='major',labelsize = 20, length=10, width=1, direction='in')
        axsamples.get_xaxis().set_major_locator(MaxNLocator(5))
        #labels = axsamples.get_xticklabels()
        #axsamples.set_xticklabels(labels)
        
    
    
    #plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    #order = [0,1,5,4,2,3]
    order = [0,4,2,1,5,3]
    by_label = OrderedDict(zip(labels,lines))
    plt.legend([list(by_label.values())[idx] for idx in order],[list(by_label.keys())[idx] for idx in order],loc='lower center',ncol=6,bbox_to_anchor=(-1.7,0.97),prop={'size': 20})
    out = args.out
    if out is not None:
        plt.savefig(out,dpi=300)
    plt.show()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default=None, help="Save fig to file.")
    args = parser.parse_args()

    plot()

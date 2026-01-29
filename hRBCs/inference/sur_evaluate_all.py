#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys

#surrogate_dir=../surrogate/nn_surrogate/trained_extracted

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import (VarConfig,
                   comp_variables_dict)

sys.path.insert(0, os.path.join(here, "..", "surrogate_all"))
sys.path.insert(0, os.path.join(here, "..", "surrogate_all", 'nn_surrogate')) # because of pickle

from nn_surrogate import Surrogate

def equilibrium():
    surrogate = Surrogate("../surrogate_all/nn_surrogate/trained")
    
    ### single
    ##A0 = 132.868
    #A0 = 160
    #v = 0.6
    #mu = 4
    #kb = 5.5
    #etam = 0.38
    #D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v, mu, kb, etam])
    #print (D, hmin, hmax)
    
    ## sequence
    
    nA0 = 100
    all_A0 = np.linspace(75, 185, nA0)
    nv = 8
    all_v = np.linspace(0.60, 0.95, nv)
    all_v = np.around(all_v,decimals=2)

    all_D = np.zeros((nv, nA0))
    all_hmin = np.zeros((nv, nA0))
    all_hmax = np.zeros((nv, nA0))
    
    for i in range(nv):
        for j in range(nA0):
            A0 = all_A0[j]
            v = all_v[i]
            mu = 4.5
            kb = 2.4
            etam = 0.38
            D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v, mu, kb, etam])
            
            all_D[i,j] = D
            all_hmin[i,j] = hmin
            all_hmax[i,j] = hmax
    
    fig, axes = plt.subplots(nrows=1,
                             ncols=3,
                             figsize=(18, 6),
                             sharey='col',
                             gridspec_kw = {'wspace':0.2, 'hspace':0})
    for i, ax in enumerate(axes):
        ax.set_xlabel(r"$A_{0} [\mu m^2]$")
        if i == 0:
            ax.set_ylabel(r"$D [\mu m]$")
            for j in range(nv):
                ax.plot(all_A0,all_D[j,:], label = f"v={all_v[j]}")
        if i == 1:
            ax.set_ylabel(r"$h_{min} [\mu m]$")
            for j in range(nv):
                ax.plot(all_A0,all_hmin[j,:], label = f"v={all_v[j]}")
        if i == 2:
            ax.set_ylabel(r"$h_{max} [\mu m]$")
            for j in range(nv):
                ax.plot(all_A0,all_hmax[j,:], label = f"v={all_v[j]}")
            ax.legend(bbox_to_anchor=(1.05,0),loc=3,borderaxespad=0)
    
    plt.show()

def stretching():
    surrogate = Surrogate("../surrogate_all/nn_surrogate/trained")
    
    ## sequence
    nmu = 6
    all_mu = np.linspace(3, 13, nmu)
    nv = 8
    all_v = np.linspace(0.60, 0.95, nv)
    all_v = np.around(all_v,decimals=2)
    nFext = 100
    Fext = np.linspace(0, 200, nFext)

    all_D0 = np.zeros((nmu, nv, nFext))
    all_D1 = np.zeros((nmu, nv, nFext))
    
    for i in range(nv):
        for j in range(nmu):
            A0 = 132.868
            v = all_v[i]
            mu = all_mu[j]
            kb = 2.4
            etam = 0.38
            D0, D1 = surrogate.evaluate_stretching([A0, v, mu, kb, etam], Fext)
            D0 = np.array(D0)
            D1 = np.array(D1)

            all_D0[j,i,:] = D0
            all_D1[j,i,:] = D1
    
    nx = 2;
    ny = 4;
    fig, axes = plt.subplots(nrows=nx,
                             ncols=ny,
                             figsize=(18, 8),
                             sharey='col',
                             gridspec_kw = {'wspace':0, 'hspace':0.2})
    axe = axes.ravel()
    for i, ax in enumerate(axe):
        if i>(ny-1):
            ax.set_xlabel(r"$F_{ext} [pN]$")
        ax.set_title(f"v={all_v[i]}")
        if i%ny==0:
            ax.set_ylabel(r"$D [\mu m]$")
        for j in range(nmu):
            ax.plot(Fext,all_D0[j,i,:], label = f"D0,mu={all_mu[j]}")
            ax.plot(Fext,all_D1[j,i,:], label = f"D1,mu={all_mu[j]}")
        if i==(ny-1):
            ax.legend(bbox_to_anchor=(1.05,0),loc=6,borderaxespad=0)
    
    plt.show()

def relaxation():
    surrogate = Surrogate("../surrogate_all/nn_surrogate/trained")
    
    ### single
    ##A0 = 132.868
    #A0 = 160
    #v = 0.6
    #mu = 4
    #kb = 5.5
    #etam = 0.38
    #D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v, mu, kb, etam])
    #print (D, hmin, hmax)
    
    ## sequence
    
    
    netam = 100
    all_etam = np.linspace(0.1, 2.0, netam)
    nmu = 6
    all_mu = np.linspace(3, 13, nmu)
    
    all_etam_mu = np.zeros((nmu, netam))
    all_tc = np.zeros((nmu, netam))
    
    for i in range(nmu):
        for j in range(netam):
            A0 = 132.868
            v = 0.64
            mu = all_mu[i]
            kb = 2.4
            etam = all_etam[j]
            tc = surrogate.evaluate_relaxation([A0, v, mu, kb, etam])
            
            all_tc[i,j] = tc
            all_etam_mu[i,j] = etam / mu;
    
    fig, axes = plt.subplots(nrows=1,
                             ncols=2,
                             figsize=(15, 8),
                             sharey='col',
                             gridspec_kw = {'wspace':0.2, 'hspace':0})
    for i, ax in enumerate(axes):
        ax.set_ylabel(r"$t_{c} [s]$")
        if i==0:
            ax.set_xlabel(r"$\eta _{m} [Pa*s*\mu]$")
            for i in range(nmu):
                ax.plot(all_etam,all_tc[i,:], label = f"mu={all_mu[i]}")
            ax.legend()
        else:
            ax.set_xlabel(r"$\eta _{m}/\mu [Pa*s*\mu]$")
            for i in range(nmu):
                ax.plot(all_etam_mu[i,:],all_tc[i,:], label = f"mu={all_mu[i]}")
            ax.legend()
    
    plt.show()

def fluctuation():
    surrogate = Surrogate("../surrogate_all/nn_surrogate/trained")
    
    ### single
    ##A0 = 132.868
    #A0 = 160
    #v = 0.6
    #mu = 4
    #kb = 5.5
    #etam = 0.38
    #D, hmin, hmax = surrogate.evaluate_equilibrium([A0, v, mu, kb, etam])
    #print (D, hmin, hmax)
    
    ## sequence
    
    nA0 = 6
    all_A0 = np.linspace(75, 185, nA0)
    nv = 6
    all_v = np.linspace(0.60, 0.95, nv)
    all_v = np.around(all_v,decimals=2)
    nmu = 6
    all_mu = np.linspace(3, 13, nmu)
    nkb = 100
    all_kb = np.linspace(1, 10, nkb)
    
    all_FWHM = np.zeros((nA0, nv, nmu, nkb))
    
    for i in range(nA0):
        for j in range(nv):
            for p in range(nmu):
                for q in range(nkb):
                    A0 = all_A0[i]
                    v = all_v[j]
                    mu = all_mu[p]
                    kb = all_kb[q]
                    etam = 0.38
                    FWHM = surrogate.evaluate_fluctuation([A0, v, mu, kb, etam])
                    
                    all_FWHM[i,j,p,q] = FWHM
    
    fig, axes = plt.subplots(nrows=nv,
                             ncols=nA0,
                             figsize=(15, 15),
                             sharey='col',
                             gridspec_kw = {'wspace':0.1, 'hspace':0.2})
    axe = axes.ravel()
    for i, ax in enumerate(axe):
        if i%6==0:
            ax.set_ylabel(r"$FWHM [nm]$")
        else:
            ax.set_yticks([])
        if i>29:
            ax.set_xlabel(r"$k_{b} [10^{-19}J]$")
        else:
            ax.set_xticks([])
        ax.set_title(f"A_{0}={all_A0[i%6]},v={all_v[i//6]}",pad=1)
        for p in range(nmu):
                ax.plot(all_kb,all_FWHM[i%6,i//6,p,:], label = f"mu={all_mu[p]}")
        if i==17:
            ax.legend(bbox_to_anchor=(1.05,0),loc=6,borderaxespad=0)
    
    plt.show()
    
if __name__ == "__main__":
    #equilibrium()
    #stretching()
    #relaxation()
    fluctuation()
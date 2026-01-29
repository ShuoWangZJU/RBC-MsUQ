#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys

from nn_surrogate import Surrogate

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, "..", ".."))
sys.path.insert(0, os.path.join(here, "nn_surrogate"))

from prior import surrogate_variables_dict

def main(argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('surr_dir', type=str, help="Directory containing the trained surrogate states.")
    parser.add_argument('samples', type=str, help="Evaluated samples.")
    parser.add_argument('--along', type=str, required=True, help="variable that varies.")
    args = parser.parse_args(argv)

    s = Surrogate(args.surr_dir)

    along = args.along

    df = pd.read_csv(args.samples)

    x = df[along].to_numpy()
    idx = np.argsort(x)
    x = x[idx]

    v    = df['v'].to_numpy()[idx]
    mu   = df['mu'].to_numpy()[idx]
    kb   = df['kb'].to_numpy()[idx]
    etam = df['etam'].to_numpy()[idx]
    D0   = df['D0'].to_numpy()[idx]
    Fib  = df['Fib'].to_numpy()[idx]
    
    #D0 = np.arange(1.0,1.9,0.4)
    #Fib = np.arange(10,110,10)

    sOT_force1 = np.zeros_like(Fib, dtype = np.float64)
    #sOT_force2 = np.zeros_like(Fib, dtype = np.float64)
    #sOT_force3 = np.zeros_like(Fib, dtype = np.float64)

    for i in range(len(Fib)):
        p = [v[i], mu[i], kb[i], etam[i], D0[i]]
        #print (s.evaluate_stretching(p, [Fib[i]]))
        _OT_force = s.evaluate_stretching(p, [Fib[i]])
        #print (_OT_force[0])
        sOT_force1[i] = _OT_force[0]
        #print (sOT_force1[i])
    
    #for i in range(len(Fib)):
    #    p = [D0[1]]
    #    _OT_force = s.evaluate_stretching(p, [Fib[i]])
    #    sOT_force2[i] = _OT_force[0]
    #
    #for i in range(len(Fib)):
    #    p = [D0[2]]
    #    _OT_force = s.evaluate_stretching(p, [Fib[i]])
    #    sOT_force3[i] = _OT_force[0]
    
    OT_force = df['OT_force'].to_numpy()[idx]
    
    #with open('out.txt') as f:
        
    np.savetxt("out1.txt", sOT_force1)
    #np.savetxt("out2.txt", sOT_force2)
    #np.savetxt("out3.txt", sOT_force3)
    
    fig, axes = plt.subplots(1,1)
    fmt='+k'
    sfmt='-r'

    #ax = axes[0,0]
    #axes.plot(x, OT_force, fmt)
    axes.plot(Fib, sOT_force1, sfmt)
    #axes.plot(Fib, sOT_force2, sfmt)
    #axes.plot(Fib, sOT_force3, sfmt)
    axes.set_xlabel(r'$Fib$')
    axes.set_ylabel(r'$OT_force$')

    plt.tight_layout()

    plt.show()


if __name__ == '__main__':
    main(sys.argv[1:])

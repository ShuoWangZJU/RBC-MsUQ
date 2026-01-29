#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys


def main(argv):

    # evaluate
    y = []
    nFib = 100
    Fib = np.linspace(10, 100, nFib)

    print(Fib)
    
    a = [1, 2, 3]
    b = [4, 5, 6]
    print(a, b)
    
    c = [1]
    d = c
    print(d)
    
    a1, a2, a3 = a
    print(a1)
    
    



if __name__ == '__main__':
    main(sys.argv[1:])

#!/usr/bin/env python

import numpy as np
import os
import pandas as pd
import sys

try:
    from tqdm import trange
except ImportError:
    trange = range

from SALib.sample import saltelli
from SALib.analyze import sobol

here = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

from prior import comp_variables_dict

sys.path.insert(0, os.path.join(here, "..", "surrogate_all"))
sys.path.insert(0, os.path.join(here, "..", "surrogate_all", "nn_surrogate"))

from nn_surrogate import Surrogate


def main(argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("surr_dir", type=str)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)

    surrogate = Surrogate(args.surr_dir)

    # =====================================================
    # Variables
    # =====================================================
    comp_variables = [
        comp_variables_dict["A0"],
        comp_variables_dict["v"],
        comp_variables_dict["mu"],
        comp_variables_dict["kb"],
        comp_variables_dict["etam"],
    ]
    var_names = [v.name for v in comp_variables]
    nvars = len(var_names)

    problem = {
        "num_vars": nvars,
        "names": var_names,
        "bounds": [[v.low(), v.high()] for v in comp_variables],
    }

    # =====================================================
    # Sampling
    # =====================================================
    param_values = saltelli.sample(problem, 1024*16)

    # =====================================================
    # Model evaluation
    # =====================================================
    nFext = 100
    Fext = np.linspace(0, 200, nFext)

    y = []

    print("Evaluating surrogate model...")
    for i in trange(len(param_values)):
        A0, v, mu, kb, etam = param_values[i]

        D, hmin, hmax = surrogate.evaluate_equilibrium(
            [A0, v, mu, kb, etam]
        )
        D0, D1 = surrogate.evaluate_stretching(
            [A0, v, mu, kb, etam], Fext.tolist()
        )
        tc = surrogate.evaluate_relaxation(
            [A0, v, mu, kb, etam]
        )
        FWHM = surrogate.evaluate_fluctuation(
            [A0, v, mu, kb, etam]
        )

        y.append(
            [D, hmin, hmax, tc, FWHM]
            + list(D0)
            + list(D1)
        )

    y = np.asarray(y)

    # =====================================================
    # Sobol analysis (PER OUTPUT COMPONENT)
    # =====================================================
    print("Running Sobol analysis...")
    sobol_results = [
        sobol.analyze(
            problem,
            Y,
            calc_second_order=True,
            print_to_console=False
        )
        for Y in y.T
    ]

    S1s = np.array([r["S1"] for r in sobol_results])
    STs = np.array([r["ST"] for r in sobol_results])
    S2s = np.array([r["S2"] for r in sobol_results])

    # =====================================================
    # Output name mapping (关键修正)
    # =====================================================
    obsnames = []

    # scalar outputs
    obsnames.extend(["D", "hmin", "hmax", "tc", "FWHM"])

    # D0(Fext)
    for i in range(nFext):
        obsnames.append(f"D0_Fext_{i}")

    # D1(Fext)
    for i in range(nFext):
        obsnames.append(f"D1_Fext_{i}")

    assert len(obsnames) == S1s.shape[0]

    # =====================================================
    # CSV output
    # =====================================================
    data = {
        "variables": var_names
    }

    # ---------- S1 / ST ----------
    for k, obs in enumerate(obsnames):
        data[f"S1_{obs}"] = S1s[k]
        data[f"ST_{obs}"] = STs[k]

    # ---------- S2 (严格逐输出) ----------
    for k, obs in enumerate(obsnames):
        for i in range(nvars):
            for j in range(i + 1, nvars):
                data[
                    f"S2_{obs}_{var_names[i]}_{var_names[j]}"
                ] = S2s[k, i, j]

    pd.DataFrame(data).to_csv(args.out, index=False)

    print(f"Full Sobol results saved to {args.out}")


if __name__ == "__main__":
    main(sys.argv[1:])

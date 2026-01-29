import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as mpl
import re
from itertools import combinations
plt.rcParams.update({'font.size': 20})
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']


# =====================================================
# Configuration
# =====================================================
CSV_FILE = "SA_s2.csv"   # <-- 改成你的文件名
SCALAR_OUTPUTS = ["D", "hmin", "hmax", "tc", "FWHM"]

# =====================================================
# Read data
# =====================================================
df = pd.read_csv(CSV_FILE)

var_names = df["variables"].tolist()
nvars = len(var_names)

param_pairs = list(combinations(var_names, 2))
pair_labels = [f"({i},{j})" for i, j in param_pairs]


# =====================================================
# Part 1: Scalar outputs → ONE heatmap
# =====================================================
heatmap = np.zeros((len(SCALAR_OUTPUTS), len(param_pairs)))

for oi, obs in enumerate(SCALAR_OUTPUTS):
    for pi, (v1, v2) in enumerate(param_pairs):
        col = f"S2_{obs}_{v1}_{v2}"
        if col in df.columns:
            heatmap[oi, pi] = df[col].iloc[0]
        else:
            heatmap[oi, pi] = np.nan

plt.figure(figsize=(14, 5))
im = plt.imshow(heatmap, aspect="auto", cmap="RdBu", vmin=-0.1, vmax=0.1)
plt.colorbar(im, label="Second-order Sobol index")

plt.xticks(range(len(pair_labels)), pair_labels, rotation=45, ha="right")
plt.yticks(range(len(SCALAR_OUTPUTS)), SCALAR_OUTPUTS)

plt.title("Second-order Sobol indices (scalar outputs)")
plt.tight_layout()
plt.show()


# =====================================================
# Part 2: D0 / D1 → S2 vs Fext
# =====================================================
def plot_S2_vs_Fext(prefix):
    """
    prefix: 'D0' or 'D1'
    """
    plt.figure(figsize=(10, 6))

    for v1, v2 in param_pairs:
        pattern = re.compile(
            rf"S2_{prefix}_Fext_(\d+)_{v1}_{v2}"
        )

        fext_idx = []
        s2_vals = []

        for col in df.columns:
            m = pattern.match(col)
            if m:
                fext_idx.append(int(m.group(1)))
                s2_vals.append(df[col].iloc[0])

        if fext_idx:
            idx = np.argsort(fext_idx)
            plt.plot(
                np.array(fext_idx)[idx],
                np.array(s2_vals)[idx],
                label=f"{v1}×{v2}"
            )

    plt.xlabel("Fext index")
    plt.ylabel("Second-order Sobol index")
    plt.title(f"{prefix}: second-order Sobol indices vs Fext")
    plt.legend(ncol=2, fontsize=20)
    plt.tight_layout()
    plt.show()


plot_S2_vs_Fext("D0")
plot_S2_vs_Fext("D1")

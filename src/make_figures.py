"""Build summary figures for the README from the CSVs in results/.

    python src/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
MODELS = ["SVM", "RandomForest", "LogisticRegression", "NaiveBayes"]
COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  # fixed order
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def grouped_bars(ax, groups, values, ylabel):
    w = 0.8 / len(MODELS)
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 1.5) * w, values[m], width=w - 0.02, color=COLORS[m], label=m,
               edgecolor="white", linewidth=1)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def fig_exp1():
    d = pd.read_csv(RES / "exp1_cv_pdb1075.csv")
    order = d.groupby("features")["MCC"].max().sort_values(ascending=False).index.tolist()
    piv = d.pivot(index="features", columns="model", values="MCC").loc[order]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grouped_bars(ax, [f.replace("+", "+\n") for f in order], piv, "MCC (10-fold CV mean)")
    ax.set_title("Experiment 1: feature set × model on PDB1075", loc="left", color="#191919")
    ax.set_ylim(0, 0.65)
    ax.legend(ncol=4, frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_exp1_mcc.png", dpi=150)


def fig_exp3():
    d = pd.read_csv(RES / "exp3_benchmark2024.csv").set_index("model").loc[MODELS]
    metrics = ["MCC", "AUC-ROC", "Recall(Sn)", "Specificity(Sp)"]
    vals = {m: d.loc[m, metrics].values for m in MODELS}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    grouped_bars(ax, metrics, vals, "score")
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("Experiment 3: Benchmark 2024 independent test (n = 13,452)",
                 loc="left", color="#191919")
    ax.legend(ncol=4, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_exp3_benchmark.png", dpi=150)


if __name__ == "__main__":
    fig_exp1()
    fig_exp3()
    print("saved figures to", RES)

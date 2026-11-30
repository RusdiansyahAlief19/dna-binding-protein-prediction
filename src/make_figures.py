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


def fig_exp4():
    path = RES / "exp4_imbalance_AAC_PHYS.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    fam = {"SVM-Nystroem (full)": "SVM (Nystroem, full)", "RandomForest": "Random Forest",
           "LogisticRegression": "Logistic Reg.", "NaiveBayes": "Naive Bayes"}
    base = d[(d.threshold == "default") & d.model.isin(fam)].set_index("model").loc[list(fam)]
    best = d[(d.threshold == "tuned") & d.model.isin([m + " +balanced" for m in fam])]
    best = best.assign(model=best.model.str.replace(" +balanced", "", regex=False)).set_index("model").loc[list(fam)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    x = np.arange(len(fam))
    for ax, metric in zip(axes, ["Recall(Sn)", "MCC"]):
        ax.bar(x - 0.2, base[metric], 0.38, color="#257de0", edgecolor="white", label="default (Exp. 3 setting)")
        ax.bar(x + 0.2, best[metric], 0.38, color="#f47230", edgecolor="white", label="class weight + tuned threshold")
        for xi, (b, t) in enumerate(zip(base[metric], best[metric])):
            ax.text(xi + 0.2, t + 0.015, f"{t:.2f}", ha="center", fontsize=7, color="#191919")
        ax.set_xticks(x, [v.replace(" (", "\n(") for v in fam.values()], fontsize=8)
        ax.set_title("Sensitivity" if metric == "Recall(Sn)" else "MCC", loc="left", color="#191919")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 0.9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Experiment 4: handling class imbalance on Benchmark 2024 (AAC+PHYS)",
                 x=0.01, ha="left", color="#191919", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "fig_exp4_imbalance.png", dpi=150)


def fig_exp5(tag="t12_35M"):
    path = RES / f"exp5_esm2_{tag}.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    groups = {"5a CV PDB1075": ("10-fold CV\nPDB1075", "SVM"),
              "5c Benchmark 2024 (balanced + tuned)": ("Benchmark 2024\nindependent test", "SVM-Nystroem")}
    feats = {"AAC+PHYS": "#257de0", "ESM-2": "#f47230", "ESM-2+AAC+PHYS": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(len(groups))
    for ax, metric, top in zip(axes, ["MCC", "AUC-ROC"], [0.85, 1.05]):
        for i, (f, c) in enumerate(feats.items()):
            vals = [d[(d.protocol == p) & (d.model == m) & (d.features == f)][metric].iloc[0]
                    for p, (_, m) in groups.items()]
            ax.bar(x + (i - 1) * 0.26, vals, 0.25, color=c, edgecolor="white", label=f)
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 1) * 0.26, v + 0.012, f"{v:.2f}", ha="center", fontsize=7, color="#191919")
        ax.set_xticks(x, [g for g, _ in groups.values()], fontsize=8)
        ax.set_ylim(0, top)
        ax.set_title("MCC" if metric == "MCC" else "AUC-ROC", loc="left", color="#191919")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
    fig.suptitle("Experiment 5: ESM-2 embeddings vs handcrafted features (SVM)",
                 x=0.01, ha="left", color="#191919", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "fig_exp5_esm2.png", dpi=150)


if __name__ == "__main__":
    fig_exp5()
    fig_exp1()
    fig_exp3()
    fig_exp4()
    print("saved figures to", RES)

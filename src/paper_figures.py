"""Figures for the article (preprint v2).

Run from the repository root:  python src/paper_figures.py
Writes PNG files (300 dpi) to results/figures_paper/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
OUT = RES / "figures_paper"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, INK2 = "#bdbdbd", "#191919", "#666666"
SEQ = ["#e8f1fc", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------- Fig 1 pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 101), ax.set_ylim(0, 40), ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top",
                fontsize=8.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=7, color=INK2,
                linespacing=1.35)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))

    box(1, 8, 17, 26, "Datasets", "PDB1075 (1,065)\nPDB186 (186)\nBenchmark 2024\n53,285 / 13,452", INK2)
    box(23, 8, 15, 26, "Cleaning", "non-standard\nresidues, DNA\nentries, <30 aa,\nduplicates", INK2)
    box(43, 22, 21, 13, "Hand-crafted", "AAC 20 · DPC 400\nPHYS 14 · CTD 21", ORANGE)
    box(43, 4, 21, 14, "ESM-2 (frozen)", "35M → 480-d\n150M → 640-d\nmean-pooled", BLUE)
    box(68.5, 8, 14, 26, "Classifiers", "SVM / Nyström\nRandom Forest\nLogistic Reg.\nNaive Bayes", INK2)
    box(86.5, 8, 13.5, 26, "Evaluation", "10-fold CV\nindependent\ntests\nWilcoxon,\nMcNemar,\nDeLong", INK2)
    arrow(18.6, 22.4, 21)
    ax.annotate("", xy=(42.4, 28.5), xytext=(38.6, 21), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
    ax.annotate("", xy=(42.4, 11), xytext=(38.6, 21), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
    ax.annotate("", xy=(68.4, 21), xytext=(64.6, 28.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
    ax.annotate("", xy=(68.4, 21), xytext=(64.6, 11), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
    arrow(83.1, 85.9, 21)
    ax.text(50, 38.5, "Redundancy check: PDB186 vs PDB1075 and Benchmark test vs train (CD-HIT-2D, 40%)",
            ha="center", fontsize=7, color=INK2, style="italic")
    _save(fig, "fig1_pipeline.png")


# ---------------------------------------------------- Fig 2 PDB186 leakage
def fig_leakage():
    cache = RES / "pdb186_identity.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        from data_loader import load_dataset  # noqa: E402
        from redundancy import max_identity_to_train  # noqa: E402
        raw = ROOT / "data" / "raw"
        tr, te = load_dataset(raw / "PDB1075.fasta"), load_dataset(raw / "PDB186.fasta")
        ident = max_identity_to_train(te["sequence"].tolist(), tr["sequence"].tolist())
        df = pd.DataFrame({"id": te["id"], "label": te["label"], "max_identity": ident})
        df.to_csv(cache, index=False)
    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for lab, color, name in [(1, BLUE, "DNA-binding"), (0, ORANGE, "non-binding")]:
        ax.hist(df.loc[df.label == lab, "max_identity"] * 100, bins=bins * 100, color=color,
                alpha=0.85, label=name, rwidth=0.88)
    ax.axvline(40, color=INK2, lw=1, ls="--")
    n_ident = int((df.max_identity >= 0.999).sum())
    n_nr = int((df.max_identity < 0.4).sum())
    ax.text(41.5, ax.get_ylim()[1] * 0.92, "40% cut-off", fontsize=7.5, color=INK2)
    ax.annotate(f"{n_ident} of 186 proteins\nidentical to training", xy=(99, n_ident * 0.55),
                xytext=(60, ax.get_ylim()[1] * 0.62), fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.text(2, ax.get_ylim()[1] * 0.92, f"{n_nr} kept\n(<40%)", fontsize=7.5, color=INK)
    ax.set_xlabel("Max. sequence identity to PDB1075 (%)")
    ax.set_ylabel("Proteins in PDB186")
    ax.legend(loc="upper center", fontsize=7.5, ncol=2, bbox_to_anchor=(0.5, 1.12))
    _save(fig, "fig2_pdb186_leakage.png")


# ----------------------------------------------- Fig 3 exp1 heatmap (MCC)
def fig_cv_heatmap():
    d = pd.read_csv(RES / "exp1_cv_pdb1075.csv")
    order_m = ["SVM", "RandomForest", "LogisticRegression", "NaiveBayes"]
    labels_m = ["SVM", "Random Forest", "Logistic Reg.", "Naive Bayes"]
    piv = d.pivot(index="features", columns="model", values="MCC")
    piv = piv[[m for m in order_m if m in piv.columns]]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    im = ax.imshow(piv.values, cmap=cmap, vmin=0.2, vmax=0.55, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), labels_m[:piv.shape[1]], rotation=20, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    best = np.unravel_index(np.nanargmax(piv.values), piv.shape)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.44 else INK,
                    weight="bold" if (i, j) == best else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("MCC (10-fold CV)", color=INK)
    cb.outline.set_visible(False)
    _save(fig, "fig3_cv_heatmap.png")


# ------------------------------------------- Fig 4 ROC + PR on Benchmark 2024
def fig_roc_pr():
    p150 = pd.read_csv(RES / "exp5b_bench2024_predictions_t30_150M.csv.gz")
    p35 = pd.read_csv(RES / "exp5b_bench2024_predictions_t12_35M.csv.gz")
    y = p150["label"].values
    curves = [("AAC+PHYS", p150["score_AAC+PHYS"], ORANGE),
              ("ESM-2 35M", p35["score_ESM-2"], AQUA),
              ("ESM-2 150M", p150["score_ESM-2"], BLUE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for name, s, c in curves:
        fpr, tpr, _ = roc_curve(y, s)
        a1.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        a2.plot(rc, pr, color=c, lw=2, label=f"{name} (PR-AUC {auc(rc, pr):.3f})")
    a1.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    a2.axhline(y.mean(), color=GRAY, lw=1, ls="--")
    a2.text(0.02, y.mean() + 0.02, f"chance = {y.mean():.2f}", fontsize=7, color=INK2)
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision–recall", ylim=(0.2, 1.02))
    for a in (a1, a2):
        a.legend(loc="lower right" if a is a1 else "upper right", fontsize=7)
        a.title.set_fontsize(9)
    _save(fig, "fig4_roc_pr_benchmark.png")


# ------------------------------------------- Fig 5 confusion matrices
def fig_confusion():
    p = pd.read_csv(RES / "exp5b_bench2024_predictions_t30_150M.csv.gz")
    y = p["label"].values
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8))
    for ax, (col, title) in zip(axes, [("pred_AAC+PHYS", "AAC+PHYS"), ("pred_ESM-2", "ESM-2 150M")]):
        cm = confusion_matrix(y, p[col].values, labels=[1, 0])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{frac[i, j]:.0%}", ha="center", va="center",
                        fontsize=8, color="white" if frac[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["DBP", "non-DBP"])
        ax.set_yticks([0, 1], ["DBP", "non-DBP"])
        ax.set_xlabel("Predicted"), ax.set_ylabel("Actual")
        ax.set_title(title, fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    _save(fig, "fig5_confusion_benchmark.png")


# ------------------------------------------- Fig 6 comparison with tools
def fig_tools():
    rows = [("ScanProsite", 0.3723, "tool"), ("BLAST", 0.4020, "tool"), ("HMMER", 0.4146, "tool"),
            ("AAC+PHYS (this work)", 0.419, "ours_hc"), ("LSTM-CNN_Fusion", 0.4257, "tool"),
            ("Local-DPP", 0.4493, "tool"), ("ESM-2 35M + AAC+PHYS (this work)", 0.568, "ours"),
            ("ESM-2 150M (this work)", 0.583, "ours")]
    colors = {"tool": GRAY, "ours_hc": ORANGE, "ours": BLUE}
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for i, (n, v, k) in enumerate(rows):
        ax.barh(i, v, color=colors[k], height=0.62)
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.66)
    ax.set_xlabel("MCC on Benchmark 2024 test set (n = 13,452)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.text(0.99, -0.10, "Tool values: Table 6 of Luo et al. (2025)", ha="right", fontsize=6.5, color=INK2)
    _save(fig, "fig6_tools_comparison.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_leakage()
    fig_cv_heatmap()
    fig_roc_pr()
    fig_confusion()
    fig_tools()

"""Single-column (83 mm) versions of the article figures for the JIKI template.

Run from the repository root:  python src/paper_figures_jiki.py
Writes results/figures_jiki/*.png (300 dpi, 6-8 pt text).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures_jiki"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#bdbdbd", "#191919", "#666666"
SEQ = ["#e8f1fc", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
CMAP = LinearSegmentedColormap.from_list("seq", SEQ)
W = 3.3  # inches, one column

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
})


def _save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(W, 3.3))
    ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=2",
                                    fc="white", ec=color, lw=1.2))
        ax.text(x + w / 2, y + h - 3, title, ha="center", va="top", fontsize=7.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 12, body, ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.3)

    def arr(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

    box(2, 74, 42, 24, "Datasets", "PDB1075 · PDB186\nBenchmark 2024", INK2)
    box(56, 74, 42, 24, "Cleaning", "drop invalid, short\nand duplicate entries", INK2)
    arr((44.8, 86), (55.2, 86))
    box(2, 40, 42, 24, "Hand-crafted", "AAC · DPC · PHYS · CTD", ORANGE)
    box(56, 40, 42, 24, "ESM-2 (frozen)", "35M → 480-d\n150M → 640-d", BLUE)
    arr((77, 73.2), (23, 65)), arr((77, 73.2), (77, 65))
    box(2, 4, 42, 26, "Classifiers", "SVM / Nyström\nRF · LR · NB", INK2)
    box(56, 4, 42, 26, "Evaluation", "10-fold CV, test sets\nWilcoxon, McNemar,\nDeLong", INK2)
    arr((23, 39.2), (23, 31)), arr((77, 39.2), (30, 31)), arr((44.8, 17), (55.2, 17))
    _save(fig, "fig1_pipeline.png")


def fig_leakage():
    df = pd.read_csv(RES / "pdb186_identity.csv")
    bins = np.linspace(0, 1, 21) * 100
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for lab, color, name in [(1, BLUE, "DNA-binding"), (0, ORANGE, "non-binding")]:
        ax.hist(df.loc[df.label == lab, "max_identity"] * 100, bins=bins, color=color, alpha=0.9,
                label=name, rwidth=0.88)
    ax.axvline(40, color=INK2, lw=0.8, ls="--")
    n_ident = int((df.max_identity >= 0.999).sum())
    ymax = ax.get_ylim()[1]
    ax.text(41.5, ymax * 0.9, "40% cut-off", fontsize=6.3, color=INK2)
    ax.text(3, ymax * 0.9, f"{int((df.max_identity < 0.4).sum())} kept", fontsize=6.3, color=INK)
    ax.text(44, ymax * 0.62, f"{n_ident} of 186 identical\nto training", fontsize=6.3, color=INK)
    ax.set_xlabel("Max. identity to PDB1075 (%)")
    ax.set_ylabel("Proteins")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    _save(fig, "fig2_leakage.png")


def fig_heatmap():
    d = pd.read_csv(RES / "exp1_cv_pdb1075.csv")
    order = ["SVM", "RandomForest", "LogisticRegression", "NaiveBayes"]
    labels = ["SVM", "RF", "LR", "NB"]
    piv = d.pivot(index="features", columns="model", values="MCC")[order]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    im = ax.imshow(piv.values, cmap=CMAP, vmin=0.2, vmax=0.55, aspect="auto")
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    best = np.unravel_index(np.argmax(piv.values), piv.shape)
    for i in range(piv.shape[0]):
        for j in range(4):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                    color="white" if v > 0.44 else INK, weight="bold" if (i, j) == best else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("MCC (10-fold CV)", fontsize=6.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    _save(fig, "fig3_heatmap.png")


def fig_roc_pr():
    p150 = pd.read_csv(RES / "exp5b_bench2024_predictions_t30_150M.csv.gz")
    p35 = pd.read_csv(RES / "exp5b_bench2024_predictions_t12_35M.csv.gz")
    y = p150["label"].values
    curves = [("AAC+PHYS", p150["score_AAC+PHYS"], ORANGE), ("ESM-2 35M", p35["score_ESM-2"], AQUA),
              ("ESM-2 150M", p150["score_ESM-2"], BLUE)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.6))
    for name, s, c in curves:
        fpr, tpr, _ = roc_curve(y, s)
        a1.plot(fpr, tpr, color=c, lw=1.4, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        a2.plot(rc, pr, color=c, lw=1.4, label=f"{name} (PR-AUC {auc(rc, pr):.3f})")
    a1.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls="--")
    a2.axhline(y.mean(), color=GRAY, lw=0.8, ls="--")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC")
    a2.set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall", ylim=(0.2, 1.02))
    a1.legend(loc="lower right"), a2.legend(loc="upper right")
    for a in (a1, a2):
        a.title.set_fontsize(7)
    fig.tight_layout(h_pad=1.2)
    _save(fig, "fig4_roc_pr.png")


def fig_confusion():
    p = pd.read_csv(RES / "exp5b_bench2024_predictions_t30_150M.csv.gz")
    y = p["label"].values
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9))
    for ax, (col, title) in zip(axes, [("pred_AAC+PHYS", "AAC+PHYS"), ("pred_ESM-2", "ESM-2 150M")]):
        cm = confusion_matrix(y, p[col].values, labels=[1, 0])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap=CMAP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{frac[i, j]:.0%}", ha="center", va="center",
                        fontsize=6.3, color="white" if frac[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["DBP", "non"]), ax.set_yticks([0, 1], ["DBP", "non"])
        ax.set_xlabel("Predicted"), ax.set_title(title, fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Actual")
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig5_confusion.png")


def fig_tools():
    rows = [("ScanProsite", 0.3723, "t"), ("BLAST", 0.4020, "t"), ("HMMER", 0.4146, "t"),
            ("AAC+PHYS (ours)", 0.419, "o1"), ("LSTM-CNN_Fusion", 0.4257, "t"),
            ("Local-DPP", 0.4493, "t"), ("ESM-2 35M+AAC+PHYS (ours)", 0.568, "o2"),
            ("ESM-2 150M (ours)", 0.583, "o2")]
    colors = {"t": GRAY, "o1": ORANGE, "o2": BLUE}
    fig, ax = plt.subplots(figsize=(W, 2.3))
    for i, (n, v, k) in enumerate(rows):
        ax.barh(i, v, color=colors[k], height=0.65)
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=6.3, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("MCC on the Benchmark 2024 test set")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _save(fig, "fig6_tools.png")


if __name__ == "__main__":
    for f in (fig_pipeline, fig_leakage, fig_heatmap, fig_roc_pr, fig_confusion, fig_tools):
        f()

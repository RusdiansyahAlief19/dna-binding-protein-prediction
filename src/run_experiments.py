"""Menjalankan seluruh eksperimen skripsi.

Pemakaian (dari folder proyek):
    python src/run_experiments.py --exp all          # semua
    python src/run_experiments.py --exp cv           # Eksp. 1: 10-fold CV di PDB1075
    python src/run_experiments.py --exp independent  # Eksp. 2: latih PDB1075 -> uji PDB186
    python src/run_experiments.py --exp bench2024    # Eksp. 3: dataset benchmark 2024

Hasil (CSV + gambar) disimpan di folder results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.base import clone
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_dataset          # noqa: E402
from evaluation import compute_metrics, positive_score  # noqa: E402
from features import extract                  # noqa: E402
from models import PARAM_GRIDS, SEED, build_models  # noqa: E402
from redundancy import max_identity_to_train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data/raw", ROOT / "data/processed", ROOT / "results"
for d in (PROC, RES):
    d.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = {
    "AAC": ("AAC",),
    "DPC": ("DPC",),
    "PHYS": ("PHYS",),
    "CTD": ("CTD",),
    "AAC+PHYS": ("AAC", "PHYS"),
    "AAC+PHYS+CTD": ("AAC", "PHYS", "CTD"),
    "AAC+DPC": ("AAC", "DPC"),
    "AAC+DPC+PHYS+CTD": ("AAC", "DPC", "PHYS", "CTD"),
}
ALL_GROUPS = ("AAC", "DPC", "PHYS", "CTD")
MAIN_METRICS = ["Accuracy", "Precision", "Recall(Sn)", "Specificity(Sp)", "F1", "MCC", "AUC-ROC"]


def cached_features(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Ekstrak semua grup fitur sekali, simpan ke data/processed/<name>_features.pkl."""
    path = PROC / f"{name}_features.pkl"
    if path.exists():
        return pd.read_pickle(path)
    t = time.time()
    X = extract(df["sequence"].tolist(), groups=ALL_GROUPS)
    X.to_pickle(path)
    print(f"  fitur {name}: {X.shape} ({time.time() - t:.0f} dtk)")
    return X


def select(X: pd.DataFrame, groups) -> pd.DataFrame:
    prefixes = {"AAC": "AAC_", "DPC": "DPC_", "CTD": "ctd_"}
    from features import PHYS_NAMES
    cols = []
    for g in groups:
        cols += PHYS_NAMES if g == "PHYS" else [c for c in X.columns if c.startswith(prefixes[g])]
    return X[cols]


# ------------------------------------------------------------------ Eksp. 1
def exp_cv(n_splits: int = 10):
    print("\n=== Eksperimen 1: 10-fold stratified CV pada PDB1075 ===")
    df = load_dataset(RAW / "PDB1075.fasta")
    X_all, y = cached_features("pdb1075", df), df["label"].values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows, fold_rows = [], []
    for fs_name, groups in FEATURE_SETS.items():
        X = select(X_all, groups).values
        for m_name, model in build_models().items():
            per_fold = []
            for k, (tr, va) in enumerate(skf.split(X, y)):
                clf = clone(model).fit(X[tr], y[tr])
                met = compute_metrics(y[va], clf.predict(X[va]), positive_score(clf, X[va]))
                per_fold.append(met)
                fold_rows.append({"features": fs_name, "model": m_name, "fold": k,
                                  **{m: met[m] for m in MAIN_METRICS}})
            pf = pd.DataFrame(per_fold)
            row = {"features": fs_name, "n_features": X.shape[1], "model": m_name}
            for m in MAIN_METRICS:
                row[m] = pf[m].mean()
                row[m + "_std"] = pf[m].std()
            rows.append(row)
            print(f"  {fs_name:18s} {m_name:18s} Acc={row['Accuracy']:.3f} "
                  f"MCC={row['MCC']:.3f} AUC={row['AUC-ROC']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(RES / "exp1_cv_pdb1075.csv", index=False)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RES / "exp1_cv_folds.csv", index=False)

    # Uji statistik: Friedman antar 4 model pada set fitur terbaik (berdasar MCC rata-rata)
    best_fs = res.groupby("features")["MCC"].mean().idxmax()
    piv = folds[folds.features == best_fs].pivot(index="fold", columns="model", values="MCC")
    stat, p = friedmanchisquare(*[piv[c] for c in piv.columns])
    best_model = piv.mean().idxmax()
    pairs = {c: wilcoxon(piv[best_model], piv[c]).pvalue for c in piv.columns if c != best_model}
    stats = {"best_feature_set": best_fs, "friedman_chi2": stat, "friedman_p": p,
             "best_model": best_model, "wilcoxon_p_vs_best": pairs}
    (RES / "exp1_stat_tests.json").write_text(json.dumps(stats, indent=2))
    print("  Uji statistik:", stats)
    return res


# ------------------------------------------------------------------ Eksp. 2
def exp_independent(feature_set: str | None = None):
    if feature_set is None:  # ambil set fitur terbaik dari Eksp. 1 (MCC rata-rata 4 model)
        p = RES / "exp1_stat_tests.json"
        feature_set = json.loads(p.read_text())["best_feature_set"] if p.exists() else "AAC+PHYS"
    print(f"\n=== Eksperimen 2: GridSearch di PDB1075 -> uji independen PDB186 ({feature_set}) ===")
    tr_df = load_dataset(RAW / "PDB1075.fasta")
    te_df = load_dataset(RAW / "PDB186.fasta")
    groups = FEATURE_SETS[feature_set]
    Xtr = select(cached_features("pdb1075", tr_df), groups).values
    Xte = select(cached_features("pdb186", te_df), groups).values
    ytr, yte = tr_df["label"].values, te_df["label"].values

    ident = max_identity_to_train(te_df["sequence"].tolist(), tr_df["sequence"].tolist())
    nr = ident < 0.4
    print(f"  PDB186: {int((ident >= 0.999).sum())} sekuens identik dgn PDB1075; "
          f"{int(nr.sum())} tersisa pada identitas <40% (DBP={int(yte[nr].sum())})")

    rows, best_params = [], {}
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m_name, model in build_models().items():
        gs = GridSearchCV(model, PARAM_GRIDS[m_name], scoring="matthews_corrcoef",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
        gs.fit(Xtr, ytr)
        best_params[m_name] = gs.best_params_
        clf = gs.best_estimator_
        prob, pred = positive_score(clf, Xte), clf.predict(Xte)
        for subset, mask in [("PDB186 (asli)", np.ones_like(yte, bool)),
                             ("PDB186 non-redundan <40%", nr)]:
            met = compute_metrics(yte[mask], pred[mask], prob[mask])
            rows.append({"test_set": subset, "model": m_name, "n_test": int(mask.sum()),
                         "cv_MCC_train": gs.best_score_, **met})
        fpr, tpr, _ = roc_curve(yte, prob)
        ax.plot(fpr, tpr, label=f"{m_name} (AUC={rows[-2]['AUC-ROC']:.3f})")
        print(f"  {m_name:18s} best={gs.best_params_}  PDB186 Acc={rows[-2]['Accuracy']:.3f} "
              f"MCC={rows[-2]['MCC']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"ROC pada PDB186 ({feature_set})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "exp2_roc_pdb186.png", dpi=150)
    pd.DataFrame(rows).to_csv(RES / "exp2_independent_pdb186.csv", index=False)
    (RES / "exp2_best_params.json").write_text(json.dumps(best_params, indent=2, default=str))


# ------------------------------------------------------------------ Eksp. 3
def exp_bench2024(svm_max_train: int = 15000):
    print("\n=== Eksperimen 3: Benchmark 2024 (train/test bebas redundansi) ===")
    tr_df = load_dataset(RAW / "benchmark2024/Train.fasta")
    te_df = load_dataset(RAW / "benchmark2024/Test.fasta")
    Xtr = cached_features("bench2024_train", tr_df).values
    Xte = cached_features("bench2024_test", te_df).values
    ytr, yte = tr_df["label"].values, te_df["label"].values
    rows = []
    for m_name, model in build_models().items():
        Xfit, yfit = Xtr, ytr
        if m_name == "SVM" and len(ytr) > svm_max_train:  # SVM RBF O(n^2): pakai subsampel stratified
            Xfit, _, yfit, _ = train_test_split(Xtr, ytr, train_size=svm_max_train,
                                                stratify=ytr, random_state=SEED)
        t = time.time()
        clf = clone(model).fit(Xfit, yfit)
        met = compute_metrics(yte, clf.predict(Xte), positive_score(clf, Xte))
        rows.append({"model": m_name, "n_train": len(yfit), "n_test": len(yte),
                     "fit_seconds": round(time.time() - t, 1), **met})
        print(f"  {m_name:18s} Acc={met['Accuracy']:.3f} MCC={met['MCC']:.3f} AUC={met['AUC-ROC']:.3f}")
    pd.DataFrame(rows).to_csv(RES / "exp3_benchmark2024.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["all", "cv", "independent", "bench2024"])
    a = ap.parse_args()
    if a.exp in ("all", "cv"):
        exp_cv()
    if a.exp in ("all", "independent"):
        exp_independent()
    if a.exp in ("all", "bench2024"):
        exp_bench2024()

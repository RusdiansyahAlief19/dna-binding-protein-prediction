"""Menjalankan seluruh eksperimen skripsi.

Pemakaian (dari folder proyek):
    python src/run_experiments.py --exp all          # semua
    python src/run_experiments.py --exp cv           # Eksp. 1: 10-fold CV di PDB1075
    python src/run_experiments.py --exp independent  # Eksp. 2: latih PDB1075 -> uji PDB186
    python src/run_experiments.py --exp bench2024    # Eksp. 3: dataset benchmark 2024
    python src/run_experiments.py --exp imbalance    # Eksp. 4: class weight + threshold tuning
    python src/run_experiments.py --exp esm          # Eksp. 5: ESM-2 embedding (butuh src/esm_embeddings.py)
    python src/run_experiments.py --exp esm-stats    # Eksp. 5b: uji signifikansi ESM-2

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


# ------------------------------------------------------------------ Eksp. 4
def _imbalance_models(n_features: int):
    """Model untuk Eksp. 4 (hyperparameter sama dengan Eksp. 3). SVM penuh memakai aproksimasi kernel RBF (Nystroem) agar
    bisa dilatih dengan seluruh 53 ribu sekuens; SVM RBF eksak tetap disertakan (15k)."""
    from sklearn.kernel_approximation import Nystroem
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    def pipe(clf, nys=False):
        steps = [("scaler", StandardScaler())]
        if nys:
            steps.append(("nys", Nystroem(kernel="rbf", gamma=1.0 / n_features, n_components=2000,
                                          random_state=SEED)))
        return Pipeline(steps + [("clf", clf)])

    out = {}
    for cw in (None, "balanced"):
        tag = "" if cw is None else " +balanced"
        out["SVM-RBF (15k)" + tag] = (pipe(SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw,
                                                random_state=SEED)), 15000)
        out["SVM-Nystroem (full)" + tag] = (pipe(LinearSVC(C=1.0, class_weight=cw, dual=False,
                                                           max_iter=5000, random_state=SEED),
                                                 nys=True), None)
        out["RandomForest" + tag] = (pipe(RandomForestClassifier(
            n_estimators=500, n_jobs=-1, random_state=SEED,
            class_weight=None if cw is None else "balanced_subsample")), None)
        out["LogisticRegression" + tag] = (pipe(LogisticRegression(
            C=1.0, max_iter=5000, class_weight=cw, random_state=SEED)), None)
    out["NaiveBayes"] = (pipe(GaussianNB()), None)
    out["NaiveBayes +balanced"] = (pipe(GaussianNB(priors=[0.5, 0.5])), None)
    return out


def _best_threshold(y, score):
    """Threshold yang memaksimalkan MCC (dicari di data validasi, bukan data uji)."""
    from sklearn.metrics import matthews_corrcoef
    cands = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197)))
    mccs = [matthews_corrcoef(y, (score >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(mccs))])


def exp_imbalance(feature_set: str = "ALL"):
    """Eksp. 4: atasi ketidakseimbangan kelas (1 DBP : 2 non-DBP) di Benchmark 2024.

    Untuk tiap model: (a) threshold default, (b) threshold dipilih pada 20% data latih
    yang disisihkan (validasi) untuk memaksimalkan MCC. Model akhir dilatih ulang pada
    seluruh data latih lalu dievaluasi sekali pada data uji.
    """
    print(f"\n=== Eksperimen 4: class weight + threshold tuning, Benchmark 2024 ({feature_set}) ===")
    tr_df = load_dataset(RAW / "benchmark2024/Train.fasta")
    te_df = load_dataset(RAW / "benchmark2024/Test.fasta")
    Xtr_all = cached_features("bench2024_train", tr_df)
    Xte_all = cached_features("bench2024_test", te_df)
    if feature_set != "ALL":
        Xtr_all, Xte_all = select(Xtr_all, FEATURE_SETS[feature_set]), select(Xte_all, FEATURE_SETS[feature_set])
    Xtr, Xte = Xtr_all.values, Xte_all.values
    ytr, yte = tr_df["label"].values, te_df["label"].values
    idx_fit, idx_val = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr,
                                        random_state=SEED)
    rows = []
    for m_name, (model, max_n) in _imbalance_models(Xtr.shape[1]).items():
        def sub(idx):
            if max_n and len(idx) > max_n:
                idx, _ = train_test_split(idx, train_size=max_n, stratify=ytr[idx], random_state=SEED)
            return idx
        t = time.time()
        # 1) pilih threshold di data validasi
        f_idx = sub(idx_fit)
        clf = clone(model).fit(Xtr[f_idx], ytr[f_idx])
        thr = _best_threshold(ytr[idx_val], positive_score(clf, Xtr[idx_val]))
        # 2) latih ulang di seluruh data latih, uji sekali di data uji
        a_idx = sub(np.arange(len(ytr)))
        clf = clone(model).fit(Xtr[a_idx], ytr[a_idx])
        score = positive_score(clf, Xte)
        secs = round(time.time() - t, 1)
        for mode, pred in [("default", clf.predict(Xte)), ("tuned", (score >= thr).astype(int))]:
            met = compute_metrics(yte, pred, score)
            rows.append({"features": feature_set, "model": m_name, "threshold": mode,
                         "threshold_value": thr if mode == "tuned" else None,
                         "n_train": len(a_idx), "fit_seconds": secs, **met})
        print(f"  {m_name:30s} default MCC={rows[-2]['MCC']:.3f} Sn={rows[-2]['Recall(Sn)']:.3f} | "
              f"tuned MCC={rows[-1]['MCC']:.3f} Sn={rows[-1]['Recall(Sn)']:.3f} ({secs}s)")
    out = RES / f"exp4_imbalance_{feature_set.replace('+', '_')}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


# ------------------------------------------------------------------ Eksp. 5
def load_esm(name: str, df: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Embedding ESM-2 dari src/esm_embeddings.py, dicek urutannya sama dengan df."""
    path = PROC / f"esm2_{tag}_{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} belum ada: jalankan src/esm_embeddings.py dulu "
                                "(lihat notebooks/esm2_embeddings_colab.ipynb)")
    z = np.load(path)
    assert len(z["id"]) == len(df) and (z["id"] == df["id"].astype(str).values).all(), \
        f"urutan {path.name} tidak cocok dengan dataset"
    X = z["X"].astype(np.float32)
    return pd.DataFrame(X, columns=[f"ESM_{i}" for i in range(X.shape[1])])


def _esm_feature_sets(hand: pd.DataFrame, esm: pd.DataFrame) -> dict:
    ap = select(hand, FEATURE_SETS["AAC+PHYS"]).reset_index(drop=True)
    return {"AAC+PHYS": ap, "ESM-2": esm, "ESM-2+AAC+PHYS": pd.concat([esm, ap], axis=1)}


def _esm_models(n_features: int, balanced: bool):
    from sklearn.kernel_approximation import Nystroem
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC
    cw = "balanced" if balanced else None
    sc = ("scaler", StandardScaler())
    return {
        "SVM": Pipeline([sc, ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw,
                                          random_state=SEED))]),
        "SVM-Nystroem": Pipeline([sc, ("nys", Nystroem(kernel="rbf", gamma=1.0 / n_features,
                                                      n_components=2000, random_state=SEED)),
                                  ("clf", LinearSVC(C=1.0, class_weight=cw, dual=False,
                                                    max_iter=5000, random_state=SEED))]),
        "RandomForest": Pipeline([sc, ("clf", RandomForestClassifier(
            n_estimators=500, n_jobs=-1, random_state=SEED,
            class_weight="balanced_subsample" if balanced else None))]),
        "LogisticRegression": Pipeline([sc, ("clf", LogisticRegression(
            C=1.0, max_iter=5000, class_weight=cw, random_state=SEED))]),
    }


def exp_esm(tag: str = "t12_35M"):
    """Eksp. 5: embedding ESM-2 vs fitur buatan tangan (AAC+PHYS) vs gabungan.

    5a  10-fold CV di PDB1075 (protokol Eksp. 1)
    5b  latih PDB1075 -> uji PDB186, termasuk subset non-redundan <40% (protokol Eksp. 2)
    5c  Benchmark 2024 dengan class weight + threshold tuning (protokol Eksp. 4)
    """
    print(f"\n=== Eksperimen 5: ESM-2 ({tag}) vs fitur buatan tangan ===")
    tr_df, te_df = load_dataset(RAW / "PDB1075.fasta"), load_dataset(RAW / "PDB186.fasta")
    fs_tr = _esm_feature_sets(cached_features("pdb1075", tr_df), load_esm("pdb1075", tr_df, tag))
    fs_te = _esm_feature_sets(cached_features("pdb186", te_df), load_esm("pdb186", te_df, tag))
    ytr, yte = tr_df["label"].values, te_df["label"].values
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    small = ("SVM", "RandomForest", "LogisticRegression")

    rows = []
    for fs_name, Xdf in fs_tr.items():                                   # 5a
        X = Xdf.values
        for m_name in small:
            model = _esm_models(X.shape[1], balanced=False)[m_name]
            per = [compute_metrics(ytr[va], (c := clone(model).fit(X[tr], ytr[tr])).predict(X[va]),
                                   positive_score(c, X[va])) for tr, va in skf.split(X, ytr)]
            pf = pd.DataFrame(per)
            row = {"protocol": "5a CV PDB1075", "features": fs_name, "n_features": X.shape[1],
                   "model": m_name, **{m: pf[m].mean() for m in MAIN_METRICS},
                   **{m + "_std": pf[m].std() for m in MAIN_METRICS}}
            rows.append(row)
            print(f"  5a {fs_name:16s} {m_name:18s} MCC={row['MCC']:.3f} AUC={row['AUC-ROC']:.3f}")

    ident = max_identity_to_train(te_df["sequence"].tolist(), tr_df["sequence"].tolist())
    nr = ident < 0.4
    for fs_name in fs_tr:                                                 # 5b
        Xa, Xb = fs_tr[fs_name].values, fs_te[fs_name].values
        for m_name in small:
            clf = clone(_esm_models(Xa.shape[1], balanced=False)[m_name]).fit(Xa, ytr)
            prob, pred = positive_score(clf, Xb), clf.predict(Xb)
            for subset, mask in [("5b PDB186", np.ones_like(yte, bool)),
                                 ("5b PDB186 non-redundant <40%", nr)]:
                met = compute_metrics(yte[mask], pred[mask], prob[mask])
                rows.append({"protocol": subset, "features": fs_name, "n_features": Xa.shape[1],
                             "model": m_name, **{m: met[m] for m in MAIN_METRICS}})
            print(f"  5b {fs_name:16s} {m_name:18s} MCC={rows[-2]['MCC']:.3f} "
                  f"(non-redundant MCC={rows[-1]['MCC']:.3f})")

    btr, bte = load_dataset(RAW / "benchmark2024/Train.fasta"), load_dataset(RAW / "benchmark2024/Test.fasta")
    bs_tr = _esm_feature_sets(cached_features("bench2024_train", btr), load_esm("bench2024_train", btr, tag))
    bs_te = _esm_feature_sets(cached_features("bench2024_test", bte), load_esm("bench2024_test", bte, tag))
    y2, y2te = btr["label"].values, bte["label"].values
    idx_fit, idx_val = train_test_split(np.arange(len(y2)), test_size=0.2, stratify=y2,
                                        random_state=SEED)
    for fs_name in bs_tr:                                                 # 5c
        Xa, Xb = bs_tr[fs_name].values, bs_te[fs_name].values
        for m_name in ("SVM-Nystroem", "RandomForest", "LogisticRegression"):
            model = _esm_models(Xa.shape[1], balanced=True)[m_name]
            t = time.time()
            clf = clone(model).fit(Xa[idx_fit], y2[idx_fit])
            thr = _best_threshold(y2[idx_val], positive_score(clf, Xa[idx_val]))
            clf = clone(model).fit(Xa, y2)
            score = positive_score(clf, Xb)
            met = compute_metrics(y2te, (score >= thr).astype(int), score)
            rows.append({"protocol": "5c Benchmark 2024 (balanced + tuned)", "features": fs_name,
                         "n_features": Xa.shape[1], "model": m_name,
                         "fit_seconds": round(time.time() - t, 1),
                         **{m: met[m] for m in MAIN_METRICS}})
            print(f"  5c {fs_name:16s} {m_name:18s} MCC={met['MCC']:.3f} AUC={met['AUC-ROC']:.3f} "
                  f"Sn={met['Recall(Sn)']:.3f}")
    pd.DataFrame(rows).to_csv(RES / f"exp5_esm2_{tag}.csv", index=False)
    return rows


# ------------------------------------------------------------------ Eksp. 5b
def exp_esm_stats(tag: str = "t12_35M", bench: bool = True, n_boot: int = 1000):
    """Eksp. 5b: apakah keunggulan ESM-2 signifikan secara statistik?

    PDB1075  : 10-fold CV (fold sama dengan Eksp. 1), SVM; Wilcoxon signed-rank per fold pada MCC/AUC.
    Bench2024: SVM-Nystroem balanced + threshold tuned (protokol Eksp. 4/5c);
               bootstrap 95% CI untuk MCC & AUC, McNemar (prediksi), DeLong (AUC).
    """
    from itertools import combinations
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    from stats_tests import bootstrap_ci, delong_test, mcnemar_test
    print(f"\n=== Eksperimen 5b: uji signifikansi ESM-2 ({tag}) ===")
    out = {"tag": tag}

    df = load_dataset(RAW / "PDB1075.fasta")
    fs = _esm_feature_sets(cached_features("pdb1075", df), load_esm("pdb1075", df, tag))
    y = df["label"].values
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = {}
    for name, Xdf in fs.items():
        X = Xdf.values
        model = _esm_models(X.shape[1], balanced=False)["SVM"]
        folds[name] = pd.DataFrame([compute_metrics(y[va], (c := clone(model).fit(X[tr], y[tr])).predict(X[va]),
                                                    positive_score(c, X[va]))
                                    for tr, va in skf.split(X, y)])
    cv = {}
    for a, b in combinations(fs, 2):
        cv[f"{b} vs {a}"] = {m: {"mean_diff": float((folds[b][m] - folds[a][m]).mean()),
                                 "wilcoxon_p": float(wilcoxon(folds[b][m], folds[a][m]).pvalue)}
                             for m in ("MCC", "AUC-ROC")}
    out["pdb1075_cv_svm"] = {"per_feature_set": {k: {m: float(v[m].mean()) for m in ("MCC", "AUC-ROC")}
                                                 for k, v in folds.items()},
                             "pairwise": cv}
    for k, v in cv.items():
        print(f"  CV  {k:32s} dMCC={v['MCC']['mean_diff']:+.3f} p={v['MCC']['wilcoxon_p']:.4f} | "
              f"dAUC={v['AUC-ROC']['mean_diff']:+.3f} p={v['AUC-ROC']['wilcoxon_p']:.4f}")

    if bench:
        btr, bte = load_dataset(RAW / "benchmark2024/Train.fasta"), load_dataset(RAW / "benchmark2024/Test.fasta")
        tr_fs = _esm_feature_sets(cached_features("bench2024_train", btr), load_esm("bench2024_train", btr, tag))
        te_fs = _esm_feature_sets(cached_features("bench2024_test", bte), load_esm("bench2024_test", bte, tag))
        y2, yte = btr["label"].values, bte["label"].values
        idx_fit, idx_val = train_test_split(np.arange(len(y2)), test_size=0.2, stratify=y2, random_state=SEED)
        preds, scores, per = {}, {}, {}
        for name in tr_fs:
            Xa, Xb = tr_fs[name].values, te_fs[name].values
            model = _esm_models(Xa.shape[1], balanced=True)["SVM-Nystroem"]
            clf = clone(model).fit(Xa[idx_fit], y2[idx_fit])
            thr = _best_threshold(y2[idx_val], positive_score(clf, Xa[idx_val]))
            clf = clone(model).fit(Xa, y2)
            scores[name] = positive_score(clf, Xb)
            preds[name] = (scores[name] >= thr).astype(int)
            per[name] = {"MCC_95CI": bootstrap_ci(matthews_corrcoef, yte, preds[name], n_boot=n_boot),
                         "AUC_95CI": bootstrap_ci(roc_auc_score, yte, scores[name], n_boot=n_boot)}
            print(f"  B24 {name:16s} MCC={per[name]['MCC_95CI'][0]:.3f} "
                  f"[{per[name]['MCC_95CI'][1]:.3f}, {per[name]['MCC_95CI'][2]:.3f}]  "
                  f"AUC={per[name]['AUC_95CI'][0]:.3f} "
                  f"[{per[name]['AUC_95CI'][1]:.3f}, {per[name]['AUC_95CI'][2]:.3f}]")
        pair = {}
        for a, b in combinations(tr_fs, 2):
            pair[f"{b} vs {a}"] = {"mcnemar": mcnemar_test(yte, preds[b], preds[a]),
                                   "delong": delong_test(yte, scores[b], scores[a])}
            print(f"  B24 {b} vs {a}: McNemar p={pair[f'{b} vs {a}']['mcnemar']['p']:.2e}, "
                  f"DeLong p={pair[f'{b} vs {a}']['delong']['p']:.2e}")
        out["bench2024_svm_nystroem"] = {"per_feature_set": per, "pairwise": pair}
        pd.DataFrame({"id": bte["id"].values, "label": yte,
                      **{f"score_{k}": v for k, v in scores.items()},
                      **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
            RES / f"exp5b_bench2024_predictions_{tag}.csv.gz", index=False)
    path = RES / f"exp5b_stats_{tag}.json"
    if path.exists() and not bench:          # jangan hapus hasil benchmark yang sudah ada
        old = json.loads(path.read_text())
        old.update(out)
        out = old
    path.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["all", "cv", "independent", "bench2024", "imbalance", "esm", "esm-stats"])
    ap.add_argument("--no-bench", action="store_true", help="esm-stats: only PDB1075 part")
    ap.add_argument("--esm-tag", default="t12_35M", help="ESM-2 model tag for --exp esm")
    ap.add_argument("--features", default="ALL", help="feature set for --exp imbalance (ALL or a key of FEATURE_SETS)")
    a = ap.parse_args()
    if a.exp in ("all", "cv"):
        exp_cv()
    if a.exp in ("all", "independent"):
        exp_independent()
    if a.exp in ("all", "bench2024"):
        exp_bench2024()
    if a.exp in ("all", "imbalance"):
        exp_imbalance(a.features)
    if a.exp == "esm":            # butuh embedding ESM-2 (src/esm_embeddings.py)
        exp_esm(a.esm_tag)
    if a.exp == "esm-stats":
        exp_esm_stats(a.esm_tag, bench=not a.no_bench)

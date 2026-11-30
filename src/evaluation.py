"""Metrik evaluasi klasifikasi biner DBP (1) vs non-DBP (0)."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall(Sn)": recall_score(y_true, y_pred, zero_division=0),
        "Specificity(Sp)": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def positive_score(clf, X):
    """Skor kelas positif untuk AUC: probabilitas jika ada, selain itu decision_function (SVM)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)

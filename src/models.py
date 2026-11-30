"""Definisi 4 model ML konvensional + ruang hyperparameter untuk GridSearchCV."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def build_models():
    """Setiap model dibungkus Pipeline(StandardScaler -> clf) supaya scaling
    di-fit hanya pada data latih di tiap fold (mencegah data leakage)."""
    return {
        "SVM": Pipeline([("scaler", StandardScaler()),
                         ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED))]),
        "RandomForest": Pipeline([("scaler", StandardScaler()),
                                  ("clf", RandomForestClassifier(n_estimators=500, n_jobs=-1,
                                                                 random_state=SEED))]),
        "NaiveBayes": Pipeline([("scaler", StandardScaler()),
                                ("clf", GaussianNB())]),
        "LogisticRegression": Pipeline([("scaler", StandardScaler()),
                                        ("clf", LogisticRegression(C=1.0, max_iter=5000,
                                                                   random_state=SEED))]),
    }


PARAM_GRIDS = {
    "SVM": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 1e-3, 1e-4]},
    "RandomForest": {"clf__n_estimators": [300, 500], "clf__max_features": ["sqrt", 0.1],
                     "clf__min_samples_leaf": [1, 3]},
    "NaiveBayes": {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]},
    "LogisticRegression": {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
}

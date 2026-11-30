"""Evaluation helpers: metrics, cross-validation tables, plots."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import cross_validate

CV_SCORING = {"accuracy": "accuracy", "precision": "precision",
              "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def score_probabilities(model, X):
    """Return P(class=1) using predict_proba or decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_model(model, X, y, threshold=None):
    """Compute Accuracy / Precision / Recall / F1 / ROC-AUC on (X, y)."""
    proba = score_probabilities(model, X)
    pred = model.predict(X) if threshold is None else (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
    }


def cv_table(models, X, y, cv):
    """Cross-validate several models; return (summary mean±std, raw fold scores)."""
    rows, raw = [], {}
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        raw[name] = res
        row = {"Model": name}
        for m in CV_SCORING:
            s = res[f"test_{m}"]
            row[m] = f"{s.mean():.3f} ± {s.std():.3f}"
            row[f"_{m}_mean"] = s.mean()
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    return df, raw


def plot_confusion_matrices(models, X, y, class_names=("Healthy", "Diabetic"), ncols=3):
    n = len(models)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, model) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=class_names,
                                              cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(name)
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_roc_curves(models, X, y):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X, y, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    plt.show()

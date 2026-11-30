"""Preprocessing building blocks (leakage-safe).

Every transformer learns its statistics ONLY in fit() (i.e. from the training
data) and re-uses them in transform(). Put them inside a sklearn Pipeline and
cross-validation / the test set can never leak information.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

TARGET = "Outcome"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
# In this dataset a value of 0 is physiologically impossible for these columns,
# so 0 really means "missing".
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Replace impossible zeros by NaN so they can be imputed later."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        cols = self.columns if self.columns is not None else ZERO_AS_MISSING
        X[cols] = X[cols].replace(0, np.nan)
        return X


class IQRClipper(BaseEstimator, TransformerMixin):
    """Outlier handling: clip each column to [Q1 - k*IQR, Q3 + k*IQR].

    The bounds are learned on the training data only.
    """

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        A = pd.DataFrame(X)
        q1, q3 = A.quantile(0.25), A.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.factor * iqr).to_numpy()
        self.upper_ = (q3 + self.factor * iqr).to_numpy()
        return self

    def transform(self, X):
        A = pd.DataFrame(X).copy()
        A[:] = np.clip(A.to_numpy(dtype=float), self.lower_, self.upper_)
        return A


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature extraction: add 3 domain-inspired features (row-wise, no leakage)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        A = pd.DataFrame(X).copy()
        A["Glucose_BMI"] = A["Glucose"] * A["BMI"] / 1000
        A["Insulin_Glucose"] = A["Insulin"] / A["Glucose"]
        A["Age_per_Pregnancy"] = A["Age"] / (A["Pregnancies"] + 1)
        return A


def make_pipeline(model=None, scaler="standard", clip_outliers=True,
                  zero_to_nan=True, add_features=False, clip_factor=1.5):
    """Build the full pipeline: clean -> impute -> clip -> (features) -> scale -> model.

    scaler: "standard" (z-score), "minmax" (0-1) or None.
    If model is None only the preprocessing pipeline is returned.
    """
    steps = []
    if zero_to_nan:
        steps.append(("zero_to_nan", ZeroToNaN()))
    steps.append(("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")))
    if clip_outliers:
        steps.append(("clipper", IQRClipper(factor=clip_factor)))
    if add_features:
        steps.append(("features", FeatureEngineer()))
    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        steps.append(("scaler", MinMaxScaler()))
    if model is not None:
        steps.append(("model", model))
    return Pipeline(steps)

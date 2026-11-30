"""Team innovations: risk levels + explainable per-patient report."""
import numpy as np
import pandas as pd


def risk_level(prob, low=0.30, high=0.60):
    """Translate a probability into a human-friendly risk category."""
    if prob < low:
        return "Low"
    if prob < high:
        return "Medium"
    return "High"


def explain_patient(lr_pipeline, patient_df):
    """Local explanation using a Logistic-Regression pipeline.

    contribution_i = coefficient_i * standardized_value_i  (log-odds units)
    Positive = pushes towards diabetes, negative = protective.
    """
    Xp = lr_pipeline[:-1].transform(patient_df)
    coefs = lr_pipeline[-1].coef_[0]
    contrib = pd.Series(np.asarray(Xp)[0] * coefs, index=patient_df.columns)
    return contrib.sort_values(ascending=False)

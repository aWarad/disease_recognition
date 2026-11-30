"""Streamlit dashboard — Disease Recognition (Diabetes).  Run:  streamlit run app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.insights import risk_level, explain_patient  # noqa: F401  (needed to unpickle/use)

st.set_page_config(page_title="Diabetes Recognition", page_icon="🩺", layout="wide")


@st.cache_resource
def load_artifacts():
    return joblib.load("models/artifacts.joblib")


try:
    A = load_artifacts()
except FileNotFoundError:
    st.error("models/artifacts.joblib not found. Run the notebook first (section 12 saves the models).")
    st.stop()

FEATURES = A["features"]
ref = A["ref_data"]
DEFAULTS = {"Pregnancies": 2, "Glucose": 120, "BloodPressure": 70, "SkinThickness": 25,
            "Insulin": 80, "BMI": 30.0, "DiabetesPedigreeFunction": 0.47, "Age": 33}
RANGES = {"Pregnancies": (0, 17), "Glucose": (0, 250), "BloodPressure": (0, 140), "SkinThickness": (0, 100),
          "Insulin": (0, 900), "BMI": (0.0, 70.0), "DiabetesPedigreeFunction": (0.0, 2.5), "Age": (18, 90)}


def analyse(row: pd.DataFrame, model_name: str, use_thr: bool):
    model = A["models"][model_name]
    prob = float(model.predict_proba(row)[0, 1])
    thr = A["threshold"] if use_thr else 0.5
    cl = int(A["kmeans"].predict(A["kmeans_prep"].transform(row))[0])
    return prob, thr, A["cluster_names"][cl], cl


st.title("🩺 Diabetes Recognition Dashboard")
st.caption("Pattern Recognition project • classification (KNN, SVM, ...) + K-means clustering. "
           "Educational tool — not a medical diagnosis.")

st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Classifier", list(A["models"]), index=list(A["models"]).index(A["best_name"]))
use_thr = st.sidebar.checkbox(f"Use recall-tuned threshold ({A['threshold']:.2f})", value=True,
                              help="Team innovation: threshold tuned to catch more diabetic patients.")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single patient", "📂 Batch (CSV)", "📊 Model comparison", "🧩 Clusters & data"])

# ---------------- single patient ----------------
with tab1:
    st.subheader("Enter patient data")
    cols = st.columns(4)
    values = {}
    for i, f in enumerate(FEATURES):
        lo, hi = RANGES[f]
        with cols[i % 4]:
            if isinstance(lo, float):
                values[f] = st.number_input(f, lo, hi, float(DEFAULTS[f]), step=0.01 if f == "DiabetesPedigreeFunction" else 0.1)
            else:
                values[f] = st.number_input(f, lo, hi, int(DEFAULTS[f]), step=1)
    st.caption("Tip: 0 in Glucose / BloodPressure / SkinThickness / Insulin / BMI is treated as *missing* and imputed automatically.")

    if st.button("Analyse patient", type="primary"):
        row = pd.DataFrame([values])[FEATURES]
        prob, thr, cname, cl = analyse(row, model_name, use_thr)
        pred = "Diabetic" if prob >= thr else "Healthy"
        lvl = risk_level(prob)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", pred)
        c2.metric("Diabetes probability", f"{prob:.1%}")
        c3.metric("Risk level", lvl)
        c4.metric("K-means group", cname)
        st.progress(min(max(prob, 0.0), 1.0))

        left, right = st.columns(2)
        with left:
            st.markdown("**What drives this patient's risk?** (Logistic-Regression explanation)")
            contrib = explain_patient(A["explainer"], row).sort_values()
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.barh(contrib.index, contrib.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in contrib.values])
            ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("← protective | increases risk →")
            st.pyplot(fig)
        with right:
            st.markdown("**Patient vs. training population (percentile)**")
            perc = {f: float((ref[f] <= row[f].iloc[0]).mean() * 100) for f in FEATURES}
            st.bar_chart(pd.Series(perc, name="percentile"))
        st.markdown("**All classifiers' opinion**")
        votes = {n: float(m.predict_proba(row)[0, 1]) for n, m in A["models"].items()}
        st.bar_chart(pd.Series(votes, name="P(diabetes)"))

# ---------------- batch ----------------
with tab2:
    st.subheader("Upload a CSV with the 8 feature columns")
    st.code(", ".join(FEATURES))
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            Xn = data[FEATURES]
            model = A["models"][model_name]
            probs = model.predict_proba(Xn)[:, 1]
            thr = A["threshold"] if use_thr else 0.5
            out = data.copy()
            out["P(diabetes)"] = probs.round(3)
            out["Prediction"] = np.where(probs >= thr, "Diabetic", "Healthy")
            out["Risk level"] = [risk_level(p) for p in probs]
            cl = A["kmeans"].predict(A["kmeans_prep"].transform(Xn))
            out["Cluster"] = [A["cluster_names"][int(c)] for c in cl]
            st.dataframe(out, use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
            if "Outcome" in data.columns:
                from sklearn.metrics import classification_report
                st.text(classification_report(data["Outcome"], (probs >= thr).astype(int), target_names=["Healthy", "Diabetic"]))

# ---------------- comparison ----------------
with tab3:
    st.subheader("Algorithm comparison")
    test_res = pd.read_csv("models/test_results.csv", index_col=0)
    cv_res = pd.read_csv("models/cv_results.csv", index_col=0)
    a, b = st.columns(2)
    a.markdown("**Test set**"); a.dataframe(test_res.style.format("{:.3f}").background_gradient(cmap="Greens"))
    b.markdown("**5-fold cross-validation (train)**"); b.dataframe(cv_res.style.format("{:.3f}").background_gradient(cmap="Blues"))
    metric = st.selectbox("Metric to plot", list(test_res.columns), index=3)
    st.bar_chart(test_res[metric].sort_values())

# ---------------- clusters ----------------
with tab4:
    st.subheader("K-means patient groups")
    st.dataframe(pd.read_csv("models/cluster_profile.csv", index_col=0))
    st.subheader("Training data explorer")
    f = st.selectbox("Feature", FEATURES)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for lab, col in [(0, "#4C72B0"), (1, "#DD8452")]:
        ax.hist(ref.loc[ref["Outcome"] == lab, f], bins=25, alpha=0.6, color=col, label=["Healthy", "Diabetic"][lab])
    ax.legend(); ax.set_xlabel(f); st.pyplot(fig)

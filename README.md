# Disease Recognition — Diabetes (Pattern Recognition project)

## Setup
    python -m venv venv
    venv\Scripts\activate.bat
    pip install -r requirements.txt

## Run
1. Open `disease_recognition.ipynb` in VS Code (select the `venv` kernel) and **Run All** — trains everything and saves `models/`.
2. Dashboard: `streamlit run app.py`

## Structure
- `data/diabetes.csv` — Pima Indians Diabetes dataset (Kaggle)
- `src/preprocessing.py` — cleaning, imputation, outlier clipping, scaling, feature engineering
- `src/evaluation.py` — metrics, CV tables, confusion-matrix / ROC plots
- `src/clustering.py` — K-means helpers
- `src/insights.py` — risk level + explainable patient report (team innovation)
- `app.py` — Streamlit dashboard

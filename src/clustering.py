"""K-means helpers."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def elbow_silhouette(Xp, k_range=range(2, 11), seed=42):
    """Inertia (elbow) and silhouette score for each k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xp)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xp, km.labels_)})
    return pd.DataFrame(rows)


def cluster_profile(X_raw, labels, y=None):
    """Mean of every feature per cluster (+ size and diabetes rate if y given)."""
    prof = X_raw.assign(Cluster=labels).groupby("Cluster").mean()
    prof.insert(0, "Size", pd.Series(labels).value_counts().sort_index().values)
    if y is not None:
        prof["Diabetes_rate"] = pd.Series(np.asarray(y)).groupby(np.asarray(labels)).mean().values
    return prof.round(2)

"""K-Means selection and a standalone DBSCAN benchmark on scaled features."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from backend.core.clustering import fit_kmeans


def recommend_k(sweep: list[dict]) -> int:
    """Choose the smallest k within 0.02 of the highest base-seed silhouette."""
    best = max(row["silhouette"] for row in sweep)
    return min(row["k"] for row in sweep if row["silhouette"] >= best - 0.02)


def analyze_features(cleaned: pd.DataFrame, k: int | None = None,
                     scaler: str = "standard", seed: int = 42) -> dict:
    """Fit each feasible k with ten seeds and describe the selected base-seed fit."""
    transform = StandardScaler() if scaler == "standard" else RobustScaler()
    scaled = np.ascontiguousarray(transform.fit_transform(cleaned))
    upper = min(10, len(cleaned) - 1, len(np.unique(scaled, axis=0)))
    if upper < 2:
        raise ValueError("Silhouette needs at least two distinct feature vectors and three rows.")
    if k is not None and not 2 <= k <= upper:
        raise ValueError(f"Choose k from 2 to {upper} for these {len(cleaned)} usable rows.")

    sweep = []
    models = {}
    for count in range(2, upper + 1):
        scores = []
        for offset in range(10):
            model = fit_kmeans(scaled, count, (seed + offset) % 2**32)
            scores.append(float(silhouette_score(scaled, model.labels_)))
            if offset == 0:
                models[count] = model
        sweep.append(dict(k=count, inertia=float(models[count].inertia_), silhouette=scores[0],
                          stability=dict(silhouette_mean=float(np.mean(scores)),
                                         silhouette_std=float(np.std(scores)))))

    recommended = recommend_k(sweep)
    chosen = recommended if k is None else k
    model = models[chosen]
    row = sweep[chosen - 2]
    projection = PCA(n_components=2, random_state=seed)
    coords = projection.fit_transform(scaled)
    points = [dict(pc1=float(x), pc2=float(y), cluster=int(label))
              for (x, y), label in zip(coords, model.labels_)]
    centers = transform.inverse_transform(model.cluster_centers_)
    standard = StandardScaler().fit(cleaned.to_numpy())
    z_centers = standard.transform(centers)
    clusters = []
    for label, size in enumerate(np.bincount(model.labels_, minlength=chosen)):
        name = f"Cluster {label}"
        clusters.append(dict(id=label, size=int(size), share=float(size / len(cleaned)),
                             raw_centroid=dict(zip(cleaned.columns, centers[label])),
                             z_score_centroid=dict(zip(cleaned.columns, z_centers[label])),
                             persona=name, description=name))
    warnings = [] if upper == 10 else [f"The usable rows and distinct feature vectors limit the sweep to k={upper}."]
    return dict(k=chosen, k_recommended=recommended, features=list(cleaned.columns),
                metrics=dict(inertia=row["inertia"], silhouette=row["silhouette"]),
                stability=row["stability"], k_sweep=sweep, points=points, clusters=clusters,
                pca_explained_variance=projection.explained_variance_ratio_.tolist(), warnings=warnings)


def dbscan_benchmark(scaled: np.ndarray) -> list[dict]:
    """Score each grid setting on its non-noise rows and report coverage."""
    results = []
    for eps in (0.25, 0.5, 0.75, 1.0):
        for min_samples in (3, 5):
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)
            keep = labels != -1
            count = len(np.unique(labels[keep]))
            score = None
            if 2 <= count < keep.sum():
                score = float(silhouette_score(scaled[keep], labels[keep]))
            results.append(dict(eps=eps, min_samples=min_samples, clusters=count,
                                noise_fraction=float((~keep).mean()), silhouette=score))
    return results

"""K-Means selection and a standalone DBSCAN benchmark on scaled features."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from backend.core.bundle import build_bundle
from backend.core.clustering import fit_kmeans
from backend.core.personas import describe_centers


def recommend_k(sweep: list[dict]) -> int:
    """Choose the smallest k within 0.02 of the highest base-seed silhouette."""
    best = max(row["silhouette"] for row in sweep)
    return min(row["k"] for row in sweep if row["silhouette"] >= best - 0.02)


def fit_selection(cleaned, k, scaler, seed, *, full_sweep):
    """Reuse the chosen base-seed model for every downstream result."""
    transform = StandardScaler() if scaler == "standard" else RobustScaler()
    scaled = np.ascontiguousarray(transform.fit_transform(cleaned))
    upper = min(10, len(cleaned) - 1, len(np.unique(scaled, axis=0)))
    if upper < 2:
        raise ValueError("Silhouette needs at least two distinct feature vectors and three rows.")
    if k is not None and not 2 <= k <= upper:
        raise ValueError(f"Choose k from 2 to {upper} for these {len(cleaned)} usable rows.")

    sweep = []
    models = {}
    counts = range(2, upper + 1) if full_sweep or k is None else [k]
    for count in counts:
        scores = []
        for offset in range(10 if full_sweep else 1):
            model = fit_kmeans(scaled, count, (seed + offset) % 2**32)
            if full_sweep or k is None:
                scores.append(float(silhouette_score(scaled, model.labels_)))
            if offset == 0:
                models[count] = model
        if not scores:
            continue
        sweep.append(dict(k=count, inertia=float(models[count].inertia_), silhouette=scores[0],
                          stability=dict(silhouette_mean=float(np.mean(scores)),
                                         silhouette_std=float(np.std(scores)))))

    recommended = recommend_k(sweep) if sweep else k
    chosen = recommended if k is None else k
    return transform, scaled, models[chosen], recommended, sweep


def cluster_profiles(cleaned, categories, transform, model):
    centers = transform.inverse_transform(model.cluster_centers_)
    if isinstance(transform, StandardScaler):
        z_centers = model.cluster_centers_
    else:
        z_centers = StandardScaler().fit(cleaned.to_numpy()).transform(centers)
    profiles = describe_centers(list(cleaned.columns), centers, z_centers, categories)
    clusters = []
    for label, size in enumerate(np.bincount(model.labels_, minlength=model.n_clusters)):
        name, description = profiles[label]
        clusters.append(dict(id=label, size=int(size), share=float(size / len(cleaned)),
                             raw_centroid=dict(zip(cleaned.columns, centers[label])),
                             z_score_centroid=dict(zip(cleaned.columns, z_centers[label])),
                             persona=name, description=description))
    return clusters


def analyze_features(cleaned: pd.DataFrame, k: int | None = None, scaler: str = "standard",
                     seed: int = 42, categories: dict | None = None) -> dict:
    categories = categories or {}
    transform, scaled, model, recommended, sweep = fit_selection(cleaned, k, scaler, seed, full_sweep=True)
    chosen = model.n_clusters
    upper = sweep[-1]["k"]
    row = sweep[chosen - 2]
    projection = PCA(n_components=2, random_state=seed)
    coords = projection.fit_transform(scaled)
    points = [dict(pc1=float(x), pc2=float(y), cluster=int(label))
              for (x, y), label in zip(coords, model.labels_)]
    clusters = cluster_profiles(cleaned, categories, transform, model)
    bundle = build_bundle(cleaned, categories, scaler, transform, model, [c["persona"] for c in clusters])
    warnings = [] if upper == 10 else [f"The usable rows and distinct feature vectors limit the sweep to k={upper}."]
    for c in clusters:
        if c["share"] < 0.05:
            warnings.append(f"{c['persona']} contains {c['size']} of {len(cleaned)} rows (under 5%).")
    return dict(model_bundle=bundle.model_dump(), k=chosen, k_recommended=recommended, features=list(cleaned.columns),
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

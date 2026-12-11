"""K-Means selection and a standalone DBSCAN benchmark on scaled features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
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


SILHOUETTE_SAMPLE = 2000
SAMPLE_SEED = 42


def score_model(scaled, model):
    """Use a fixed row sample for large inputs, independent of the model seed."""
    if len(scaled) <= SILHOUETTE_SAMPLE:
        return float(silhouette_score(scaled, model.labels_))
    try:
        return float(silhouette_score(scaled, model.labels_, sample_size=SILHOUETTE_SAMPLE,
                                      random_state=SAMPLE_SEED))
    except ValueError:
        # A uniform sample may miss every minority group. Reserve one row per label.
        rng = np.random.RandomState(SAMPLE_SEED)
        order = rng.permutation(len(scaled))
        if np.unique(model.labels_[order[:SILHOUETTE_SAMPLE]]).size != 1:
            raise
        _, first = np.unique(model.labels_[order], return_index=True)
        rest = np.delete(order, first)
        indices = np.r_[order[first], rest[:SILHOUETTE_SAMPLE - len(first)]]
        return float(silhouette_score(scaled[indices], model.labels_[indices]))


@dataclass
class Selection:
    transform: StandardScaler | RobustScaler
    scaled: np.ndarray
    model: KMeans
    sweep: list[dict]
    warnings: list[str]


def fit_selection(cleaned, k, scaler, seed):
    """Fit one specified k, or score the feasible candidates and retain the recommendation."""
    transform = StandardScaler() if scaler == "standard" else RobustScaler()
    scaled = np.ascontiguousarray(transform.fit_transform(cleaned))
    upper = min(10, len(cleaned) - 1, len(np.unique(scaled, axis=0)))
    if upper < 2:
        raise ValueError("Silhouette needs at least two distinct feature vectors and three rows.")
    if k is not None and not 2 <= k <= upper:
        raise ValueError(f"Choose k from 2 to {upper} for these {len(cleaned)} usable rows.")

    warnings = []
    if upper < 10:
        warnings.append(f"The usable rows and distinct feature vectors limit the sweep to k={upper}.")
    if len(scaled) > SILHOUETTE_SAMPLE:
        warnings.append(f"Silhouette uses a fixed-seed sample of {SILHOUETTE_SAMPLE:,} of "
                        f"{len(scaled):,} usable rows. Fits and inertia use all usable rows.")
    if k is not None:
        return Selection(transform, scaled, fit_kmeans(scaled, k, seed), [], warnings)

    sweep = []
    models = {}
    for count in range(2, upper + 1):
        model = fit_kmeans(scaled, count, seed)
        models[count] = model
        sweep.append(dict(k=count, inertia=float(model.inertia_), silhouette=score_model(scaled, model)))
    return Selection(transform, scaled, models[recommend_k(sweep)], sweep, warnings)


def selection_metrics(selection, seed, include_stability):
    """Reuse the base score and count its seed exactly once in the ten-seed summary."""
    model = selection.model
    if selection.sweep:
        base = next(row["silhouette"] for row in selection.sweep if row["k"] == model.n_clusters)
    else:
        base = score_model(selection.scaled, model)
    stability = None
    if include_stability:
        scores = [base]
        for offset in range(1, 10):
            other = fit_kmeans(selection.scaled, model.n_clusters, (seed + offset) % 2**32)
            scores.append(score_model(selection.scaled, other))
        stability = dict(silhouette_mean=float(np.mean(scores)), silhouette_std=float(np.std(scores)))
    return dict(inertia=float(model.inertia_), silhouette=base), stability


def sweep_features(cleaned, scaler, seed):
    selection = fit_selection(cleaned, None, scaler, seed)
    _, stability = selection_metrics(selection, seed, include_stability=True)
    return dict(k_sweep=selection.sweep, k_recommended=selection.model.n_clusters,
                stability=stability, warnings=selection.warnings)


def cluster_profiles(cleaned, categories, transform, model, mapping=None):
    centers = transform.inverse_transform(model.cluster_centers_)
    if isinstance(transform, StandardScaler):
        z_centers = model.cluster_centers_
    else:
        z_centers = StandardScaler().fit(cleaned.to_numpy()).transform(centers)
    profiles = describe_centers(list(cleaned.columns), centers, z_centers, categories, mapping)
    clusters = []
    for label, size in enumerate(np.bincount(model.labels_, minlength=model.n_clusters)):
        name, description = profiles[label]
        clusters.append(dict(id=label, size=int(size), share=float(size / len(cleaned)),
                             raw_centroid=dict(zip(cleaned.columns, centers[label])),
                             z_score_centroid=dict(zip(cleaned.columns, z_centers[label])),
                             persona=name, description=description))
    return clusters


def analyze_features(cleaned: pd.DataFrame, k: int | None = None, scaler: str = "standard",
                     seed: int = 42, categories: dict | None = None, include_stability: bool = False,
                     mapping: dict | None = None) -> dict:
    categories = categories or {}
    selection = fit_selection(cleaned, k, scaler, seed)
    transform, scaled, model = selection.transform, selection.scaled, selection.model
    chosen = model.n_clusters
    metrics, stability = selection_metrics(selection, seed, k is None or include_stability)
    projection = PCA(n_components=2, random_state=seed)
    coords = projection.fit_transform(scaled)
    points = [dict(pc1=float(x), pc2=float(y), cluster=int(label), values=values)
              for (x, y), label, values in zip(coords, model.labels_, cleaned.to_numpy(dtype=float).tolist())]
    clusters = cluster_profiles(cleaned, categories, transform, model, mapping)
    bundle = build_bundle(cleaned, categories, scaler, transform, model, [c["persona"] for c in clusters])
    warnings = selection.warnings
    for c in clusters:
        if c["share"] < 0.05:
            warnings.append(f"{c['persona']} contains {c['size']} of {len(cleaned)} rows (under 5%).")
    return dict(model_bundle=bundle.model_dump(), k=chosen, k_recommended=chosen if k is None else None, features=list(cleaned.columns),
                metrics=metrics,
                stability=stability, k_sweep=selection.sweep, points=points, clusters=clusters,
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

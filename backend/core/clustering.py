"""Legacy K-Means fitting and display projection, without UI or file I/O."""

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def fit_kmeans(features: NDArray[np.float64], k: int = 5, seed: int = 42) -> KMeans:
    """Fit the legacy estimator on standardized features, not on the display projection."""
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit(features)


def project_pca(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project the standardized observations onto two principal components for display."""
    return PCA(n_components=2, random_state=42).fit_transform(features)

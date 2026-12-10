import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from backend.core.clustering import fit_kmeans, project_pca
from backend.core.preprocessing import clean_customers, scale_features

TESTS = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def features():
    customers = pd.read_csv(TESTS.parent / "data/default_dataset.csv")
    return scale_features(clean_customers(customers))


def test_matches_legacy_baseline(features):
    baseline = json.loads((TESTS / "fixtures/legacy_baseline.json").read_text())
    model = fit_kmeans(features)
    sizes = sorted(np.bincount(model.labels_).tolist())
    assert sizes == baseline["sorted_cluster_sizes"]
    assert model.inertia_ == pytest.approx(baseline["inertia"], rel=1e-9)
    assert silhouette_score(features, model.labels_) == pytest.approx(
        baseline["silhouette"], rel=1e-9
    )
    expected = baseline["inertias_by_k"]
    for k in range(2, 7):
        assert fit_kmeans(features, k).inertia_ == pytest.approx(expected[str(k)], rel=1e-9)


def test_pca_matches_legacy_projection(features):
    expected = PCA(n_components=2, random_state=42).fit_transform(features)
    np.testing.assert_allclose(project_pca(features), expected, atol=1e-10)

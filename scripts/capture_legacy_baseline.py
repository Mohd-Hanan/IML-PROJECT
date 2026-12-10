"""Capture the moved Streamlit app's actual default fit, independent of backend.core."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backend/tests/fixtures/legacy_baseline.json"


def main() -> None:
    """Run the legacy Home page without a server and save aggregate metrics only."""
    state = runpy.run_path(str(ROOT / "legacy/app1.py"))
    model = state["kmeans"]
    assert (model.n_clusters, model.random_state, model.n_init) == (5, 42, 10)
    inertias, _ = state["k_diagnostics"](state["X_scaled"])
    baseline = {
        "silhouette": state["silhouette_avg"],
        "inertia": model.inertia_,
        "sorted_cluster_sizes": sorted(state["df"]["Cluster"].value_counts().tolist()),
        "inertias_by_k": dict(zip(state["K_RANGE"], inertias, strict=True)),
    }
    FIXTURE.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from backend.core.evaluation import dbscan_benchmark, recommend_k
from backend.core.schema import read_csv

TESTS = Path(__file__).resolve().parent
CSV = (TESTS.parent / "data/default_dataset.csv").read_bytes()
EXPECTED = json.loads((TESTS / "fixtures/phase3_study.json").read_text())
COLUMNS = list(read_csv(CSV).columns)


async def analyze(client, config, csv=CSV):
    return await client.post("/api/analyze", files={"file": ("customers.csv", csv)},
                             data={"config": json.dumps(config)})


@pytest.mark.anyio
@pytest.mark.parametrize("n,recommended", [(2, 3), (3, 5), (4, 9)])
async def test_measured_sweeps(client, n, recommended):
    config = {} if n == 2 else {"features": COLUMNS[-n:]}
    response = await analyze(client, config)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["features"] == COLUMNS[-n:]
    assert result["k_recommended"] == result["k"] == recommended
    sweep = result["k_sweep"]
    assert [row["k"] for row in sweep] == list(range(2, 11))
    expected_rows = EXPECTED["sweeps"][str(n)]
    for row, expected in zip(sweep, expected_rows, strict=True):
        for metric in ("silhouette", "inertia"):
            assert row[metric] == pytest.approx(expected[metric], abs=1e-6)
        # Stability for any candidate remains available on explicit request.
        fixed = (await analyze(client, dict(config, k=row["k"], include_stability=True))).json()
        assert fixed["stability"] == pytest.approx(expected["stability"], abs=1e-6)
        assert fixed["metrics"]["silhouette"] == row["silhouette"]
    assert result["stability"] == pytest.approx(expected_rows[recommended - 2]["stability"], abs=1e-6)
    assert result["metrics"]["silhouette"] == sweep[recommended - 2]["silhouette"]
    assert len(result["points"]) == sum(c["size"] for c in result["clusters"]) == 100
    assert sum(c["share"] for c in result["clusters"]) == pytest.approx(1)
    if n == 2:
        assert (await analyze(client, config)).json() == result


@pytest.mark.anyio
@pytest.mark.parametrize("missing", ["drop", "median"])
async def test_shared_cleaning(client, missing):
    csv = CSV + b"101, MALE ,35,oops,65\n102, female ,40,80,\n"
    features = COLUMNS[1:]
    params = dict(features=features, missing=missing)
    report = (await client.post("/api/validate", files={"file": ("test.csv", csv)}, params=params)).json()
    result = (await analyze(client, dict(**params, scaler="robust", k=3, seed=7), csv)).json()
    assert len(result["points"]) == report["usable_rows"]
    assert result["warnings"] == report["issues"]
    assert result["categories"] == report["categories"]
    income = COLUMNS[-2]
    data = read_csv(csv)
    numeric = data[income].replace("oops", None).astype(float)
    retained = data[COLUMNS[-1]].notna() & numeric.notna()
    expected = numeric.fillna(numeric.median()) if missing == "median" else numeric[retained]
    for cluster in result["clusters"]:
        mask = [p["cluster"] == cluster["id"] for p in result["points"]]
        assert cluster["raw_centroid"][income] == pytest.approx(expected[mask].mean())


@pytest.mark.anyio
async def test_k_limits(client):
    response = await analyze(client, {"k": 101})
    assert response.status_code == 422 and "100 usable rows" in response.json()["detail"]
    csv = b"income,spending\n" + b"1,2\n3,4\n" * 10
    result = (await analyze(client, {}, csv)).json()
    assert [r["k"] for r in result["k_sweep"]] == [2]
    assert result["warnings"]


def test_global_tie_break():
    rows = [dict(k=2, silhouette=.46), dict(k=3, silhouette=.48), dict(k=4, silhouette=.50)]
    assert recommend_k(rows) == 3


def test_dbscan_grid():
    features = read_csv(CSV)[COLUMNS[-2:]].astype(float)
    rows = dbscan_benchmark(StandardScaler().fit_transform(features))
    for actual, expected in zip(rows, EXPECTED["dbscan"], strict=True):
        assert actual == pytest.approx(expected)
    assert all(row["silhouette"] is None for row in dbscan_benchmark(np.zeros((20, 2))))


@pytest.mark.anyio
async def test_analysis_points_keep_pca_fields_and_include_feature_values(client):
    result = (await analyze(client, {"k": 3})).json()
    raw = read_csv(CSV)[result["features"]].astype(float)
    assert all({"pc1", "pc2", "cluster", "values"} <= point.keys() for point in result["points"])
    assert [point["values"] for point in result["points"]] == raw.to_numpy().tolist()

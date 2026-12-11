import io
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler, StandardScaler

from backend.core.clustering import fit_kmeans
from backend.core.evaluation import cluster_profiles
from backend.core.personas import describe_centers
from backend.core.schema import prepare_dataset, read_csv
from backend.tests.test_analysis import COLUMNS, CSV, analyze


@pytest.mark.parametrize("k", range(2, 9))
def test_personas_follow_centroids(k):
    _, frame = prepare_dataset(read_csv(CSV), COLUMNS[-2:])
    transform = StandardScaler()
    x = transform.fit_transform(frame)
    model = fit_kmeans(x, k)
    profiles = cluster_profiles(frame, {}, transform, model)
    expected = [(c["persona"], c["description"]) for c in profiles]
    assert len({name for name, _ in expected}) == k
    for cluster in profiles:
        assert cluster["description"] == " · ".join(
            f"{feature}: {cluster['raw_centroid'][feature]:.1f}" for feature in frame
        )
    order = np.roll(np.arange(k), 1)
    z = model.cluster_centers_[order]
    assert describe_centers(list(frame), transform.inverse_transform(z), z, {}) == [expected[i] for i in order]


def test_same_groups_different_seeds():
    _, frame = prepare_dataset(read_csv(CSV), COLUMNS[-2:])
    scaler = StandardScaler()
    x = scaler.fit_transform(frame)
    def membership(seed):
        model = fit_kmeans(x, 3, seed)
        profiles = cluster_profiles(frame, {}, scaler, model)
        return model.labels_, [profiles[i]["persona"] for i in model.labels_]
    ids, names = membership(42)
    for seed in range(43, 53):
        others, other_names = membership(seed)
        assert other_names == names
        if not np.array_equal(ids, others):
            break
    else:
        pytest.fail("Expected a different numbering of the same three groups.")


@pytest.mark.anyio
@pytest.mark.parametrize("scaler_type", ["standard", "robust"])
async def test_bundle_matches_sklearn(client, scaler_type):
    config = dict(features=COLUMNS[1:], scaler=scaler_type, k=4)
    result = (await analyze(client, config)).json()
    bundle = result["model_bundle"]
    report, frame = prepare_dataset(read_csv(CSV), COLUMNS[1:])
    transform = StandardScaler() if scaler_type == "standard" else RobustScaler()
    model = fit_kmeans(transform.fit_transform(frame), 4)
    customer = {f: float(frame[f].iloc[0]) for f in frame}
    customer["Gender"] = "  " + report["categories"]["Gender"][0].upper()
    async def predict(fields):
        return await client.post("/api/predict", json=dict(model_bundle=bundle, customer=fields))
    prediction = (await predict(customer)).json()
    vector = transform.transform(frame.iloc[[0]])
    assert prediction["cluster"] == model.predict(vector)[0]
    assert prediction["persona"] == result["clusters"][prediction["cluster"]]["persona"]
    assert prediction["distances"] == pytest.approx(model.transform(vector)[0])
    d1, d2 = sorted(prediction["distances"])[:2]
    assert prediction["separation"] == pytest.approx(1 - d1 / d2)
    assert prediction["warnings"] == []
    assert (await predict(dict(customer, Age=500))).json()["warnings"]
    for invalid in [dict(customer, Gender="unknown"), {}, dict(customer, Age=True), dict(customer, extra=1)]:
        assert (await predict(invalid)).status_code == 422
    malformed = dict(bundle, scale=[0] * len(frame.columns))
    assert (await client.post("/api/predict", json=dict(model_bundle=malformed, customer=customer))).status_code == 422


@pytest.mark.anyio
@pytest.mark.parametrize("k", [None, 4])
async def test_export_aligns_with_analysis(client, k):
    csv = CSV.splitlines(keepends=True)
    csv.insert(3, b"9000,Other,23,,77\n")
    payload = b"".join(csv)
    result = (await analyze(client, {"k": k}, payload)).json()
    response = await client.post("/api/export", files={"file": ("data.csv", payload)}, data={"config": json.dumps({"k": k})})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    exported = pd.read_csv(io.BytesIO(response.content))
    assert exported["CustomerID"].tolist() == pd.read_csv(io.BytesIO(CSV))["CustomerID"].tolist()
    assert exported["cluster"].tolist() == [p["cluster"] for p in result["points"]]
    assert exported["persona"].tolist() == [result["clusters"][i]["persona"] for i in exported["cluster"]]


@pytest.mark.anyio
@pytest.mark.parametrize("n,expect_warning", [(20, False), (21, True)])
async def test_small_cluster_threshold(client, n, expect_warning):
    csv = b"income,spending\n" + b"1,2\n" * (n - 1) + b"99,99\n"
    r = (await analyze(client, {"k":2}, csv)).json()
    assert any("under 5%" in w for w in r["warnings"]) == expect_warning


def test_colliding_names_use_distinguishing_feature():
    raw = np.array([[20., 25.], [35., 26.], [80., 90.]])
    z = np.array([[-1.5, -1.0], [-0.8, -0.9], [1.3, 1.2]])
    features = ["income", "spending"]
    profiles = describe_centers(features, raw, z, {})
    assert [name for name, _ in profiles] == [
        "Budget-conscious · income 20", "Budget-conscious · income 35", "Premium",
    ]
    assert describe_centers(features, raw[::-1], z[::-1], {}) == profiles[::-1]


def test_bundle_tie_and_range_margin():
    from backend.core.bundle import apply_bundle

    bundle = dict(features=["a", "b"], categories={}, scaler="standard", center=[0., 0.],
                  scale=[1., 1.], centroids=[[0., 0.], [2., 0.]], personas=["Left", "Right"],
                  feature_ranges={"a": [0., 10.], "b": [0., 10.]})
    result = apply_bundle(bundle, {"a": 1., "b": 0.})
    assert result["cluster"] == 0 and result["separation"] == 0
    assert not apply_bundle(bundle, {"a": 11., "b": 0.})["warnings"]
    assert apply_bundle(bundle, {"a": 11.1, "b": 0.})["warnings"]

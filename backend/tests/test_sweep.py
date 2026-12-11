from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.metrics import silhouette_score

from backend.core import evaluation
from backend.tests.test_analysis import CSV, analyze


@pytest.mark.anyio
async def test_sweep_and_analysis_work_counts(client, monkeypatch):
    fit = Mock(wraps=evaluation.fit_kmeans)
    monkeypatch.setattr(evaluation, "fit_kmeans", fit)
    response = await client.post("/api/sweep", files={"file": ("data.csv", CSV)}, data={"config": "{}"})
    assert response.status_code == 200
    sweep = response.json()
    assert set(sweep) == {"k_sweep", "k_recommended", "stability", "warnings"}
    assert fit.call_count == 18
    fit.reset_mock()
    auto = (await analyze(client, {"k": None})).json()
    assert fit.call_count == 18
    for field in sweep:
        assert sweep[field] == auto[field]

    fit.reset_mock()
    fast = (await analyze(client, {"k": auto["k"]})).json()
    assert fit.call_count == 1
    assert fast["k_sweep"] == [] and fast["stability"] is None and fast["k_recommended"] is None
    for field in ("metrics", "clusters", "model_bundle", "points"):
        assert fast[field] == auto[field]

    fit.reset_mock()
    requested = (await analyze(client, {"k": auto["k"], "include_stability": True})).json()
    assert fit.call_count == 10 and requested["stability"] == auto["stability"]
    invalid = await client.post("/api/sweep", files={"file": ("data.csv", CSV)}, data={"config": '{"k":4}'})
    assert invalid.status_code == 422


@pytest.mark.anyio
@pytest.mark.parametrize("count", [2000, 2001])
async def test_sampling_threshold(client, monkeypatch, count):
    rng = np.random.default_rng(15)
    values = rng.integers(0, 100, (count, 2))
    csv = "income,spending\n" + "\n".join(f"{a},{b}" for a,b in values)
    score = Mock(wraps=silhouette_score)
    monkeypatch.setattr(evaluation, "silhouette_score", score)
    response = await analyze(client, {"k": 3, "seed": 7}, csv.encode())
    assert response.status_code == 200
    result = response.json()
    scored = score.call_args
    assert len(scored.args[0]) == len(result["points"]) == count
    kwargs = {} if count == 2000 else {"sample_size": 2000, "random_state": 42}
    assert scored.kwargs == kwargs
    assert any("sample" in w for w in result["warnings"]) == (count > 2000)
    assert result["metrics"]["silhouette"] == pytest.approx(silhouette_score(*scored.args, **kwargs))


def test_sample_missing_minority_group():
    # Place the only minority row outside sklearn's fixed random sample.
    size = 2100
    rare = np.random.RandomState(42).permutation(size)[-1]
    x = np.zeros((size, 2))
    x[rare] = 10
    model = evaluation.fit_kmeans(x, 2)
    assert evaluation.score_model(x, model) == pytest.approx(1999 / 2000)

from pathlib import Path

import pytest


@pytest.mark.anyio
async def test_sample_serves_bundled_csv(client):
    sample = await client.get("/api/sample")
    assert sample.status_code == 200
    assert sample.headers["content-type"].startswith("text/csv")
    assert sample.content == (Path(__file__).resolve().parents[1] / "data/default_dataset.csv").read_bytes()


@pytest.mark.anyio
async def test_edited_mapping_drives_analysis_and_export(client):
    import json

    sample = (await client.get("/api/sample")).content
    csv = sample.replace(b"Annual Income (k$)", b"Earnings").replace(b"Spending Score (1-100)", b"Activity")
    mapping = {"income": "Earnings", "spending": "Activity", "age": None, "gender": None}
    files = {"file": ("renamed.csv", csv)}
    validation = await client.post("/api/validate", files=files, params={
        "mapping": json.dumps(mapping), "features": ["Earnings", "Activity"],
    })
    assert validation.json()["suggested_mapping"] == mapping
    config = {"mapping": mapping, "features": ["Earnings", "Activity"], "k": 3}
    result = await client.post("/api/analyze", files=files, data={"config": json.dumps(config)})
    names = {c["persona"] for c in result.json()["clusters"]}
    assert names == {"Careful high earners", "Active spenders", "Budget-conscious"}
    exported = await client.post("/api/export", files=files, data={"config": json.dumps(config)})
    assert all(name in exported.text for name in names)

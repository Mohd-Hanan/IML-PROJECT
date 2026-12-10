from pathlib import Path
from tempfile import SpooledTemporaryFile

import pytest

from backend.app import MAX_REQUEST_BYTES
from backend.core.schema import MAX_FILE_BYTES, MAX_ROWS, prepare_features, read_csv, suggest_mapping

pytestmark = pytest.mark.anyio
DEFAULT = Path(__file__).resolve().parents[1] / "data/default_dataset.csv"


async def submit(client, csv, **params):
    return await client.post("/api/validate", files={"file": ("customers.csv", csv)}, params=params)


async def test_default(client):
    response = await submit(client, DEFAULT.read_bytes())
    assert response.status_code == 200
    report = response.json()
    assert report["valid"] and report["issues"] == []
    assert report["row_count"] == report["usable_rows"] == 100
    assert len(report["preview"]) == 10
    assert report["columns"]["CustomerID"]["is_id"]
    assert "CustomerID" not in report["features"]
    assert report["suggested_mapping"] == {
        "income": "Annual Income (k$)", "spending": "Spending Score (1-100)",
        "age": "Age", "gender": "Gender",
    }


@pytest.mark.parametrize("csv", [
    b"", b"age,,income\n20,F,100", b"1,Female,23,40\n2,Male,24,50",
    b"age,Age\n20,25", b'age,income\n20,"broken', b"age,income\n20,25,30",
    b"age,income\n20", b"\xff",
])
async def test_invalid_csv(client, csv):
    response = await submit(client, csv)
    assert response.status_code == 422 and response.json()["detail"]


@pytest.mark.parametrize("csv", [
    b"x" * (MAX_FILE_BYTES + 1), b"x" * (MAX_REQUEST_BYTES + 1),
    b"Age,Income\n" + b"21,20\n" * (MAX_ROWS + 1),
])
async def test_size_limits(client, csv):
    response = await submit(client, csv)
    assert response.status_code == 413 and "at most" in response.json()["detail"]


async def test_memory_only(client, monkeypatch):
    def unexpected_rollover(self):
        pytest.fail("Upload was spooled to disk")
    monkeypatch.setattr(SpooledTemporaryFile, "rollover", unexpected_rollover)
    csv = b"age,income\n" + (b" " * 200 + b"21,30\n") * 6000
    assert (await submit(client, csv)).status_code == 200


async def test_cleaning_and_selection(client):
    header = "annual_INCOME,Spendng Score,Gender,Unused\n"
    rows = [f"{i},{i}, {' MALE ' if i % 2 else 'female'},NaN" for i in range(20)]
    rows += ["bad,1000,mAle,", ",4,Female,", rows[0]]
    csv = (header + "\n".join(rows)).encode()
    report = (await submit(client, csv)).json()
    assert report["valid"] and report["usable_rows"] == 21
    assert report["suggested_mapping"]["spending"] == "Spendng Score"
    assert report["columns"]["annual_INCOME"]["invalid_numeric"] == 1
    assert report["columns"]["Unused"]["missing"] == 23
    assert report["preview"][0]["Unused"] is None
    assert report["categories"] == {"Gender": ["female", "male"]}
    assert report["duplicate_rows"] == report["outlier_rows"] == 1
    assert "robust" in report["scaler_options"]
    assert report["dropped_rows"] == 2
    imputed = (await submit(client, csv, missing="median", features=["annual_INCOME", "Spendng Score"])).json()
    assert imputed["imputed_values"] == 2 and imputed["usable_rows"] == 23
    assert imputed["categories"] == {}
    selected = (await submit(client, csv, features=["Spendng Score", "Gender"])).json()
    assert selected["dropped_rows"] == 0 and not selected["valid"]


async def test_minimums_and_constant_column(client):
    report = (await submit(client, b"Age,Spending\n21,5\n22,5")).json()
    assert not report["valid"]
    assert report["features"] == ["Age"]
    assert any("20 usable" in issue for issue in report["issues"])
    assert any("2 usable numeric" in issue for issue in report["issues"])
    assert any("constant" in issue for issue in report["issues"])


def test_median_and_binary_codes():
    values = read_csv(b"age,gender\n10,b\n,a\n30,b")
    values["age"] = values["age"].astype(float)
    cleaned, categories, count = prepare_features(values, ["age"], "median")
    assert count == 1 and cleaned["age"].tolist() == [10, 20, 30]
    assert categories["gender"] == ["b", "a"] and cleaned["gender"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("header", ["Income", "annual_income", "ANNUAL INCOME (k$)"])
def test_income_aliases(header):
    assert suggest_mapping([header])["income"] == header

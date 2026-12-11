<h1 align="center">🛒 Customer Segmentation</h1>

<p align="center">
  <b>Group customers by age, income and spending with K-Means, get a profile and marketing idea for each group, and predict the segment of a new customer.</b>
</p>

<p align="center">
  <a href="https://customer-segmentation-iml-project.streamlit.app/"><img src="https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live demo"/></a>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
</p>

<!-- Add a screenshot of the Clustering Results page here:
<p align="center"><img src="assets/clustering-results.png" width="800" alt="Clustering results page"/></p>
-->

## What it does

A Streamlit dashboard that splits customers into segments so a business can target offers at each group. You choose how many clusters to use, see how well they separate, read a plain-language profile of every segment, and check which segment a new customer would fall into.

**Try it live:** https://customer-segmentation-iml-project.streamlit.app/

## Features

- **Dynamic clustering:** pick k from 2 to 6 and the model re-clusters instantly
- **Cluster quality:** elbow curve, silhouette score for every k, and a suggestion for the best k
- **2D visualization:** PCA projection of the customer groups, plus segment sizes
- **Data-driven personas:** every segment is named and described from its real average income, spending and age, with a marketing idea attached (for example "Cautious High Earners")
- **Predict a new customer:** enter age, income, spending score and gender to get the segment and its profile
- **Bring your own data:** upload a CSV (columns are checked, bad rows are skipped with a warning) or use the included `dataset.csv`
- **Export:** download the dataset with cluster and persona columns added

## How it works

1. Gender is label-encoded. Gender, age, annual income and spending score are standardized with `StandardScaler`.
2. K-Means (`random_state=42`, `n_init=10`) groups the customers into the chosen number of clusters.
3. The elbow method and the silhouette score show how good that choice of k is.
4. Each cluster's average income and spending are compared with the whole dataset to name the segment.
5. PCA reduces the four features to two dimensions for plotting.
6. A new customer goes through the same scaler and is assigned to the nearest cluster.

## Run it locally

```bash
git clone https://github.com/Mohd-Hanan/IML-PROJECT.git
cd IML-PROJECT
pip install -r requirements.txt
streamlit run legacy/app1.py
```

## Use your own data

Upload a CSV from the sidebar. It needs these columns, spelled exactly like this:

`Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`

## Backend

From the repository root, in a virtual environment (tested with Python 3.14):

```bash
pip install -r backend/requirements.txt
pytest -q
uvicorn backend.app:app
```

`GET /api/health` returns `{"status":"ok"}`. To validate a customer CSV locally, run

```bash
curl -F 'file=@backend/data/default_dataset.csv' http://localhost:8000/api/validate
```

The response includes a 10-row preview, column statistics, suggested header mappings, cleaning counts and a `valid` flag. Repeat the optional `features` query parameter to select columns. Use `missing=median` to fill missing numeric values. The default drops rows with incomplete selected features. The Streamlit dashboard runs independently.

Call `POST /api/sweep` once per upload or feature selection to get inertia and silhouette for each feasible k, the recommended k, and ten-seed silhouette stability at the recommendation. Send the same file and features to `POST /api/analyze` with an explicit k for a single-fit slider update.

```bash
curl -F 'file=@backend/data/default_dataset.csv' -F 'config={}' http://localhost:8000/api/sweep
curl -F 'file=@backend/data/default_dataset.csv' -F 'config={"k":3}' http://localhost:8000/api/analyze
```

An explicit k returns an empty `k_sweep` and null `k_recommended` and `stability`. Set `include_stability` to true in the JSON config to measure stability for that k. Omitting k or sending `"k": null` runs the sweep internally and returns the recommended model and stability together. Silhouette uses all usable rows up to 2,000 and a fixed-seed sample of 2,000 above that threshold. Each model is fitted on all usable rows. See the [decision record](docs/decisions.md).

The analysis response includes a centroid-based persona and a description with cluster averages. Its warnings identify any segment containing fewer than 5% of usable rows.

`POST /api/predict` accepts a JSON object with the returned `model_bundle` and a `customer` containing the selected features. Use numeric values and the original category labels. The result includes the persona, cluster ID, distances in cluster-ID order, and separation from the second-closest centroid. Separation is a relative distance gap, not a probability.

`POST /api/export` accepts the same multipart file and config as analysis. It returns a CSV of retained source rows with `cluster` and `persona` columns in source order.

DBSCAN’s 0.875 silhouette uses only 18 non-noise customers, so it is not comparable to K-Means’ 0.444 across all 100 customers. The fairer comparison uses DBSCAN settings that cluster 96–98 customers, where its silhouette is 0.22–0.23.

- [Legacy dashboard and original dataset](legacy/)
- [Framework-independent preprocessing, clustering and PCA](backend/core/)
- [Backend default dataset](backend/data/default_dataset.csv)
- [Parity and health tests](backend/tests/)
- [Phase 1 decisions and measured baseline](docs/decisions.md)

To intentionally recapture the [reference metrics](backend/tests/fixtures/legacy_baseline.json), install the root requirements and run `python scripts/capture_legacy_baseline.py`. Routine tests only read the fixture.

## Team

Group project by a team of five.

## Frontend development

Start FastAPI from the repository root with `.venv/bin/uvicorn backend.app:app --port 8000`. In a second terminal, run:

```bash
cd frontend
npm ci
npm run dev
```

Open localhost:3000. Use **Dataset → Use sample dataset → View results** to explore the bundled CSV. The development server proxies relative API requests to port 8000. To use a separate backend that permits your frontend origin, set `NEXT_PUBLIC_API_URL` to its full API base URL including `/api`. After changing backend schemas, run `npm run generate:api` from `frontend/` with the backend dependencies installed in the repository virtual environment.

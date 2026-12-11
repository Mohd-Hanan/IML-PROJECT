# PLAN.md: Customer Segmentation refactor

Project: **Customer Segmentation using K-Means** (IML course project, 3rd sem).
Repo: `Mohd-Hanan/IML-PROJECT`. Current app: single-file Streamlit app (`app1.py`, 451 lines) + `dataset.csv` + unpinned `requirements.txt`.

---

## 0. How the agent must work

Read this whole file before touching code. Then execute **one phase at a time**.

1. Do only the phase you were told to do. Do not start the next one.
2. Before coding a phase, write a short implementation plan (files to create/change, order of work) and wait for approval if asked; otherwise proceed.
3. Work in small commits (`phase-1: extract preprocessing`, etc.).
4. At the end of every phase: run the tests, then **stop and report**: what changed, test results, anything that deviated from this plan, open questions.
5. Never silently change ML behaviour (features, scaling, k range, seeds). Every ML decision must be backed by a number from the code, and must be written into `docs/decisions.md` with the numbers.
6. **Never claim in code, UI text, README or comments that**: 5 models were compared, RMSE was used, or "accuracy" was measured. The project uses **one model (K-Means)**, unsupervised, with no labels. Quality is measured with the elbow (inertia) curve, the silhouette score, and the stability of the silhouette across random seeds. (Phase 3 adds one small, clearly labelled *benchmark* against DBSCAN; that is new work, not history.)
7. Check current official docs (Vercel, Next.js, FastAPI, scikit-learn) before relying on any platform limit or API from memory. Record what you verified in `docs/decisions.md`.
8. Pin every dependency version.
9. Do not log, store or persist uploaded customer data. Process in memory only.
10. **All work happens on the Git branch `V2`.** Before anything else run `git status`, then `git checkout -b V2` (or `git checkout V2` if it exists) and confirm with `git branch --show-current`. Never commit to or force-push `main`. Push with `git push -u origin V2`. `main` keeps the original Streamlit version, so the live Streamlit app is not affected. Merging `V2` into `main` happens only when the owner explicitly approves, after Phase 5b.
11. **Stay within what the team has learned:** K-Means, the elbow method, the silhouette score and, as the only benchmark, DBSCAN. Do NOT add other algorithms or metrics (GMM, Ward/Agglomerative, Davies-Bouldin, Calinski-Harabasz, Adjusted Rand Index, etc.), even as optional extras, unless the owner asks. Every number shown in the app or docs must be explainable with those concepts.

---

## 1. Locked decisions

| Topic | Decision |
|---|---|
| ML model | K-Means only (scikit-learn), `random_state=42`, `n_init=10` unless Phase 3 evidence says otherwise |
| Hosting | **Vercel** |
| Frontend | Next.js (App Router) + TypeScript + Tailwind + Recharts |
| Backend | FastAPI (Python) on Vercel Python Functions, **stateless** |
| Layout | Monorepo: `frontend/` and `backend/`, deployed as two Vercel projects (set Root Directory per project). If current Vercel docs make a single project simpler, you may switch; record the reason |
| State | Backend keeps nothing between requests. Frontend holds the uploaded file and the "model bundle" |
| Branch | All refactor work on branch **`V2`**; `main` stays the original Streamlit version until the owner approves a merge |
| Credits | Keep the footer: "Developed by Hanan, Dilber, Dana, Abhayanth and Arya · IML Project" |
| Visual theme | Keep the dark/neon palette: `#0B0C10` background, `#1F2833` panels, `#C5C6C7` text, `#66FCF1` accent, `#45A29E` secondary. Define as Tailwind theme tokens, no inline CSS blobs |

---

## 2. Problems in the current code (what we are fixing)

1. Persona names are hard-coded to cluster IDs per k (`persona_names = {0: "Luxury"...}`). Cluster IDs are arbitrary, so personas are often wrong, and meaningless for uploaded data.
2. Column names are hard-coded (`"Gender"`, `"Annual Income (k$)"`, `"Spending Score (1-100)"`). Different headers crash the app. No validation.
3. Gender via `LabelEncoder` (alphabetical), while the predict page hard-codes `Male=1`. Works by coincidence. Gender is also scaled like a continuous feature and may dominate distances.
4. K-Means, PCA and the elbow loop are recomputed on every Streamlit rerun (no caching).
5. k slider and elbow stop at 6; silhouette only for the chosen k; no stability check.
6. Prediction slider ranges are fixed (18-70, 10-140) regardless of data.
7. Fragile CSS (auto-generated class names), empty widget label, one 451-line file, no tests, unpinned requirements.
8. No handling of missing values, duplicates, outliers, huge or malformed uploads.

---

## 3. Target architecture

```
IML-PROJECT/
├── PLAN.md
├── README.md
├── docs/decisions.md           # every ML/platform decision + numbers
├── legacy/                     # app1.py + dataset.csv, removed at end of Phase 5
├── backend/
│   ├── app.py                  # FastAPI entry; exports `app`
│   ├── requirements.txt        # pinned
│   ├── data/default_dataset.csv
│   ├── core/                   # pure Python, NO web-framework imports
│   │   ├── schema.py           # column detection, validation, mapping
│   │   ├── preprocessing.py    # cleaning, encoding, scaling
│   │   ├── clustering.py       # fit KMeans, assign, PCA projection
│   │   ├── evaluation.py       # elbow/silhouette k sweep, seed stability, DBSCAN benchmark
│   │   ├── personas.py         # data-driven persona naming
│   │   └── bundle.py           # build/apply the portable model bundle
│   └── tests/
├── frontend/                   # Next.js app
└── .github/workflows/ci.yml    # pytest + frontend lint/build
```

### API contract (stateless JSON/multipart)

- `GET /api/health` returns `{status:"ok"}`.
- `POST /api/validate` (multipart: `file`) returns row count, per-column dtype/missing/unique counts, `suggested_mapping` (income, spending, age, gender), a list of `issues`, and a 10-row preview.
- `POST /api/analyze` (multipart: `file` + `config` JSON: `features[]`, `categorical_columns[]`, `k` or `null` for auto, `scaler: "standard"|"robust"`, `seed`) returns:
  - `k`, `k_recommended`
  - `metrics {silhouette, inertia}`
  - `k_sweep[]` (k from 2 to 10: inertia, silhouette)
  - `stability {silhouette_mean, silhouette_std}` (across 10 random seeds)
  - `clusters[]` (id, size, share, raw centroid, z-score centroid, persona name and description)
  - `points[]` (pc1, pc2, cluster), `pca_explained_variance`
  - `model_bundle`, `warnings[]`
- `POST /api/sweep` (same inputs as analyze, without `k`) returns `k_sweep[]`, `k_recommended` and `stability` for the recommended k. Slow-ish; the frontend calls it once per upload or feature change.
- `POST /api/analyze` with an explicit `k` is the **fast path** used by the k slider: one fit, clusters, personas, points, bundle.
- `GET /api/sample` returns the default dataset as CSV (so the frontend's "Use sample dataset" button needs no duplicate copy).
- `POST /api/export` (same inputs as analyze) returns a CSV with the cluster and persona per row.
- `POST /api/predict` (JSON: `model_bundle`, `customer`) returns cluster, persona, distance to every centroid, and a separation score. Define separation as `1 - d_nearest / d_second_nearest`, and document that it is NOT a probability.

**Model bundle** (portable, so the backend stays stateless): feature names, categorical category lists, scaler type + center + scale, centroids in scaled space, personas, per-feature min/max (used for UI sliders).

---

## Phase 1: Restructure and scaffold (reasoning: medium)

**Goal:** same results as today, new structure.

Tasks
0. Create and switch to branch `V2` (see rule 10). Make the first commit on `V2` only after this.
1. Copy `app1.py` and `dataset.csv` into `legacy/` on `V2` (the originals remain untouched on `main`). Keep the copies runnable.
2. Write a script that runs the legacy pipeline (all 4 features, k=5, seed 42, n_init 10) and saves to `backend/tests/fixtures/legacy_baseline.json`: silhouette, inertia, sorted cluster sizes, k=2..6 inertias. Compare **sizes and metrics, not cluster IDs** (IDs are arbitrary).
3. Create `backend/core/` and extract preprocessing, clustering and PCA logic from `app1.py` into pure functions with type hints and docstrings. No Streamlit imports.
4. Create `backend/app.py` with FastAPI and `/api/health` only. Add pinned `requirements.txt` (pandas, numpy, scikit-learn, fastapi, python-multipart, pydantic, pytest, httpx).
5. Add `README.md` skeleton and `docs/decisions.md`.

Done when: `pytest` passes, including a parity test against `legacy_baseline.json`; `uvicorn` serves `/api/health`.

## Phase 2: Data intake and validation (reasoning: medium)

Tasks
1. `schema.py`: detect numeric/categorical columns; suggest mapping for income / spending / age / gender using case-insensitive fuzzy header matching (e.g. "Annual Income (k$)", "income", "annual_income").
2. Validation rules, each with a clear user-facing message: min 2 usable numeric features; min rows (e.g. 20); drop ID-like columns (unique per row, e.g. CustomerID) from features automatically; report missing values, duplicates, constant columns, non-numeric values in numeric columns.
3. Missing values: default to dropping rows with missing values in selected features, reporting how many were dropped; optional median imputation.
4. Categorical handling: explicit category lists (no alphabetical `LabelEncoder`). Binary column → 0/1 with the mapping stored in the bundle. Case-insensitive, trimmed values.
5. Outliers: detect with IQR, report a count and offer `RobustScaler`.
6. Size limits: cap file size and row count (check current Vercel request-body limits in the docs; record the value in `decisions.md`). Return a clear error when exceeded.
7. Implement `POST /api/validate`.

Done when: tests cover malformed CSV, missing headers, mixed-case gender, ID column, empty file, oversized file, all-NaN column, and the default dataset passes cleanly.

## Phase 3: Clustering quality and k selection (reasoning: medium)

Tasks
1. `evaluation.py`: k sweep for k = 2..10 with inertia (elbow) and silhouette.
2. `k_recommended`: choose by silhouette, with a documented tie-break (prefer the smaller k when silhouettes are within 0.02). Show it as a recommendation, never force it.
3. Stability: refit K-Means at the chosen k with 10 different random seeds and report the mean and standard deviation of the silhouette score. This uses only the silhouette, and shows whether the result depends on the random starting centroids. With only 100 rows in the default dataset, treat small differences between k values as noise.
4. Feature-subset study on the default dataset: {Income, Spending}, {Age, Income, Spending}, {Gender, Age, Income, Spending}. Record all metrics in `docs/decisions.md` and pick the default feature set **by the numbers**. Keep Age/Gender as user-selectable toggles. State plainly in the decision note that gender, when included, is a scaled 0/1 feature and may dominate distances.
5. Optional benchmark (clearly labelled "benchmark, not part of the original project"): compare K-Means vs **DBSCAN only** on the chosen features using the silhouette score. Tune DBSCAN with a small grid of `eps` and `min_samples` (list every setting tried and its silhouette, number of clusters and noise fraction). Exclude noise points (label -1) when computing the silhouette and report the noise fraction; if DBSCAN finds fewer than 2 clusters, report that it produced no valid silhouette. Report results honestly, including if K-Means is not the best. In `decisions.md`, also note that silhouette favours compact, round clusters, so it is biased towards K-Means in this comparison.
6. Implement `POST /api/analyze` (without personas yet; use placeholder labels "Cluster N").

Done when: tests check metric values on the default dataset against stored expectations (with tolerance), sweep length, deterministic output for a fixed seed, and graceful behaviour when k > n_samples.

## Phase 4: Personas, prediction, performance (reasoning: medium)

Tasks
1. `personas.py`: **derive** names from the cluster centroids, never from cluster IDs. Compute each cluster's z-score per feature relative to the whole dataset. Generic rule: describe a cluster by its two most extreme features ("High income · Low spending"). For recognised features (income, spending, age) map to friendly names (e.g. high/high → "Premium", high income/low spending → "Careful high earners", low income/high spending → "Enthusiastic spenders", low/low → "Budget-conscious", near-average → "Mainstream", youngest + high spending → "Young trendsetters"). Names must be unique within a result (append the distinguishing feature when two clusters collide). Include a one-line description with the actual numbers.
2. `bundle.py`: build the model bundle; `apply_bundle()` assigns a new customer using only the bundle (no refit).
3. `POST /api/predict` with distances and separation score; reject out-of-schema input with a clear message; warn when a value is far outside the training range.
4. `POST /api/export`.
5. Performance: no repeated fitting inside a request beyond what is required. Measure `/api/analyze` time on the default dataset and on a 5k-row synthetic dataset; record in `decisions.md`.

Done when: tests prove personas change correctly when cluster IDs are permuted (same data, different seed → same persona names for the same groups), names are unique, predict matches `kmeans.predict` for the same customer, and unknown categories are rejected.

## Phase 4b: Performance fix before the frontend (reasoning: medium)

**Why:** Phase 4 measured about 1.5 s for 100 rows and 43-46 s for 5,000 rows on `/api/analyze`. That is too slow for a k slider, and the 10,000-row cap would be slower still (silhouette cost grows with the square of the row count).

Tasks
1. **Profile first, don't guess.** Report where the time goes for 100 and 5,000 rows (k sweep fits, silhouette calls, seed stability, PCA, cleaning).
2. Split the work: `POST /api/sweep` (k sweep + recommended k + stability at the recommended k) and a fast `POST /api/analyze` with an explicit `k` (single fit, no sweep, no stability unless asked with `include_stability=true`). Keep `analyze` with `k=null` working by calling the sweep internally.
3. For datasets above 2,000 rows, compute silhouette on a fixed-seed random sample (scikit-learn's `sample_size` option) and say so in `warnings[]`. For 2,000 rows or fewer, results must be **identical to today** so all parity tests still pass.
4. Check the current Vercel Python function maximum duration for the plan we will use (docs, not memory), record it in `docs/decisions.md`, and make sure the slowest allowed request finishes in well under half of it. If it can't at 10,000 rows, lower the row cap and update validation, tests and README.
5. Targets (adjust only with a recorded reason): `analyze` at fixed k on 5,000 rows under 2 s; `sweep` on 5,000 rows under 10 s; 100 rows under 1 s for both.

Done when: all tests pass, the timing table (before/after) is in `docs/decisions.md`, and the slowest allowed request meets the budget.

## Phase 5: Frontend, deployment, docs (reasoning: medium; split into two sessions)

**5a: Frontend** (run as two sessions: **5a-i** = scaffold, API client with types generated from FastAPI's OpenAPI schema, Home, Dataset and Results pages; **5a-ii** = Predict page, error/loading polish, accessibility, responsive layout, frontend tests. In 5a-i, call the API through a base URL that defaults to relative `/api` with a Next.js dev rewrite to the local backend, so the same client works with or without CORS. Keep the uploaded file and results in memory only: no localStorage/sessionStorage for customer data. For datasets above 2,000 rows show a notice that analysis can take up to a minute.)
1. Next.js + TypeScript + Tailwind + Recharts. Tailwind theme tokens from the palette in section 1.
2. Pages (sidebar navigation, as in the current app): **Home**, **Dataset** (upload → validate → column mapping → preview + statistics), **Results** (k selector 2-10 with recommended-k badge and a note that nearby k values may be near-ties on silhouette, so the user should pick the k whose personas are most useful, elbow + silhouette-per-k charts, PCA scatter, cluster table with personas, silhouette card, seed-stability, download CSV), **Predict** (sliders built from `feature_ranges`, shows cluster, persona, distances, separation score).
3. Keep the file and the latest `model_bundle` in client state; debounce k changes before re-calling `/api/analyze`.
4. Loading, empty and error states for every request. Labelled form controls, keyboard navigation, sufficient colour contrast. Responsive down to phone width.
5. Add a privacy note: uploaded data is processed in memory and not stored.

**5b: Deploy, tests, docs**
1. Deploy backend and frontend to Vercel **from branch `V2`**. By default Vercel treats `main` as the production branch and gives other branches preview deployments; check the current docs and either use the `V2` preview URLs or set `V2` as the production branch for these two projects, and record which you chose. Configure CORS for the frontend origin and a `NEXT_PUBLIC_API_URL` environment variable. Verify against current Vercel docs: Python function bundle size, request body limit, timeout, cold start. Record the measured numbers.
2. CI (`.github/workflows/ci.yml`): pytest, frontend lint and build; trigger on pushes to `V2` and on pull requests targeting `main`.
3. `README.md`: what the project does, architecture diagram (text is fine), how to run locally (backend + frontend), how to deploy, how metrics should be read (no "accuracy" for unsupervised learning), limitations (K-Means assumes roughly spherical clusters; segments are only as meaningful as the features).
4. Remove `legacy/` only after the new app reproduces the legacy baseline metrics on the default dataset (all 4 features, k=5) and the owner approves.
5. Do not merge. Open a pull request `V2` → `main` with a summary of changes, and leave the merge to the owner. Before merging, the owner should tag the old version (e.g. `git tag v1-streamlit main`) so the original Streamlit app stays recoverable.

Done when: both Vercel URLs work end-to-end with the default dataset and a custom upload, CI is green, README is complete.

---

## 4. Out of scope (do not add unless asked)

User accounts or login, databases, persistent storage of uploads, deep-learning models, payment or e-commerce integrations.

## 5. Open questions for the owner

1. Final decision on the default feature set after the Phase 3 numbers.
2. Whether the Phase 3 benchmark should appear in the app UI or only in `docs/decisions.md` and the project report.
3. Custom domain, or the default `*.vercel.app` URLs.

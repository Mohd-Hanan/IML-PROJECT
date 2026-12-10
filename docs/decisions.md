# Phase 1: reproduce the dashboard

The baseline generator runs the moved dashboard on its bundled CSV, not the
extracted backend code. Of 100 customers, 100 survive legacy cleaning. Preserve
its 10-row minimum, numeric coercion, removal of incomplete feature rows, and
trim/title-case normalization of gender. Preserve the 4 features in order:
label-encoded gender, age, annual income, spending score. Standardize all 4,
including gender; CustomerID is not a feature. This is a parity decision, not a
claim that these are the best features.

Keep K-Means at k=5 by default, seed 42, 10 initializations, with the legacy
sweep of k=2 through 6. PCA uses 2 components and seed 42 for visualization
only; the model is fitted in 4 dimensions.

| k | Inertia |
|---|--------:|
| 2 | 294.294205 |
| 3 | 246.546795 |
| 4 | 193.333809 |
| 5 | 158.126595 |
| 6 | 136.297086 |

At k=5, silhouette is **0.306592315** and sorted cluster sizes are
**13, 17, 21, 22, 27**. The [baseline fixture](../backend/tests/fixtures/legacy_baseline.json)
stores full precision. Tests compare sizes exactly and metrics with a relative
tolerance of 1e-9; cluster IDs carry no meaning.

Checked the official [scikit-learn KMeans reference](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html):
an integer n_init specifies the number of initializations. We specify 10 rather
than rely on the library default. The [FastAPI first steps](https://fastapi.tiangolo.com/tutorial/first-steps/)
confirm that a GET path decorator registers the handler and a returned dictionary
is serialized as JSON. Phase 1 introduces no hosting or frontend decisions.

## Phase 2 data intake

The CSV limit is 4,000,000 bytes. The streaming multipart limit is 4,064,000 bytes including headers and boundaries, below Vercel's default 4.5 MB function request limit. The parser keeps accepted uploads in memory. The application also caps tables at 10,000 data rows and 128 columns to bound profiling work. [Vercel Functions limits](https://vercel.com/docs/functions/limitations#request-body-size) · [FastAPI file uploads and spooling](https://fastapi.tiangolo.com/tutorial/request-files/)

Validation requires 20 surviving rows and 2 varying numeric features. On the bundled CSV, 100 of 100 rows pass. All four roles match, CustomerID is excluded, and the report contains 0 issues. Named ID columns and unique text identifiers are ineligible. Continuous numeric measurements can be unique. Fuzzy header scores must reach 0.80. Recognized age, income and spending headers imply numeric data. For other columns, more than half of observed values must parse as finite numbers to infer a numeric feature.

By default, rows missing any selected feature are dropped. Median mode fills numeric gaps first. Missing categorical values still cause a row to be dropped. Duplicate records are counted and retained. Binary labels are trimmed and case-folded. Their first surviving occurrences define the explicit category list, with index 0 or 1 as the code. On the bundled CSV this gives male 0 and female 1. The response exposes this list for reuse in the future model bundle. Columns with more than 2 categories receive a diagnostic.

Values outside either quartile by more than 1.5 times the interquartile range count as outliers. The report counts each affected row once across eligible numeric columns and offers robust scaling. The default dataset has 0 such rows. RobustScaler centers on the median and scales by the interquartile range. [scikit-learn RobustScaler reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html)

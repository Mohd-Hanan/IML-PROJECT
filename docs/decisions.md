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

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

## Phase 3 feature and k selection

Use income and spending by default when both headers match. They give the highest peak silhouette, 0.4440 at k=3, compared with 0.3387 with age and 0.3544 with both age and gender. Age and gender can be selected explicitly. Gender becomes a scaled 0/1 feature and may dominate distances. For a CSV without both recognized headers, the default selection uses the eligible intake features.

All three subsets retain 100 rows and use standard scaling. Each k from 2 through 10 has 10 fits using seeds 42 through 51, each with 10 initializations. In the API, the configured seed starts that consecutive sequence, wrapping at 2³². Inertia and silhouette describe the first seed. Stability gives the mean and population standard deviation of the ten silhouettes. These measure sensitivity to starting centroids on the same rows. With 100 customers, small silhouette differences offer weak evidence for preferring a larger k. Select the smallest k within 0.02 of the highest base-seed silhouette. Manual k overrides the recommendation.

Inertia measures within-cluster squared distance in the selected scaled feature space. Read its elbow down a single subset. The two-feature inertia falls from 121.69 to 65.59 to 46.38 as k increases from 2 to 4. Its k=4 silhouette is within 0.02 of the peak, so the recommendation is 3. The three-feature recommendation is 5. With four features the peak is at 10, while 9 qualifies under the tie rule.

| Features | k | Inertia | Silhouette | Ten-seed mean ± SD |
|---|---:|---:|---:|---:|
| Income, spending | 2 | 121.6912 | 0.36758 | 0.36738 ± 0.00059 |
| Income, spending | 3 | 65.5884 | 0.44398 | 0.44398 ± 0.00000 |
| Income, spending | 4 | 46.3825 | 0.43564 | 0.43610 ± 0.00062 |
| Income, spending | 5 | 38.8433 | 0.42305 | 0.41432 ± 0.01614 |
| Income, spending | 6 | 32.5609 | 0.38536 | 0.38367 ± 0.01398 |
| Income, spending | 7 | 27.8183 | 0.37157 | 0.37165 ± 0.00741 |
| Income, spending | 8 | 23.4420 | 0.37575 | 0.37852 ± 0.01043 |
| Income, spending | 9 | 19.8240 | 0.39266 | 0.38480 ± 0.01647 |
| Income, spending | 10 | 17.3875 | 0.39502 | 0.39939 ± 0.01139 |
| Age, income, spending | 2 | 217.2473 | 0.25709 | 0.25680 ± 0.00059 |
| Age, income, spending | 3 | 163.3118 | 0.27047 | 0.26999 ± 0.00121 |
| Age, income, spending | 4 | 124.1603 | 0.30818 | 0.30587 ± 0.00171 |
| Age, income, spending | 5 | 96.5287 | 0.33875 | 0.33863 ± 0.00034 |
| Age, income, spending | 6 | 82.0074 | 0.33223 | 0.32639 ± 0.00790 |
| Age, income, spending | 7 | 71.4957 | 0.33236 | 0.33559 ± 0.00590 |
| Age, income, spending | 8 | 62.6424 | 0.32814 | 0.32278 ± 0.00577 |
| Age, income, spending | 9 | 57.4026 | 0.31505 | 0.32044 ± 0.00645 |
| Age, income, spending | 10 | 51.1191 | 0.32408 | 0.31960 ± 0.00675 |
| Gender, age, income, spending | 2 | 294.2942 | 0.27096 | 0.27096 ± 0.00000 |
| Gender, age, income, spending | 3 | 246.5468 | 0.23422 | 0.24584 ± 0.00798 |
| Gender, age, income, spending | 4 | 193.3338 | 0.28605 | 0.28241 ± 0.00407 |
| Gender, age, income, spending | 5 | 158.1266 | 0.30659 | 0.30424 ± 0.00255 |
| Gender, age, income, spending | 6 | 136.2971 | 0.31270 | 0.30745 ± 0.00542 |
| Gender, age, income, spending | 7 | 122.3131 | 0.30638 | 0.31251 ± 0.00520 |
| Gender, age, income, spending | 8 | 106.0976 | 0.32719 | 0.32284 ± 0.00703 |
| Gender, age, income, spending | 9 | 92.4021 | 0.34734 | 0.33522 ± 0.00966 |
| Gender, age, income, spending | 10 | 79.6128 | 0.35437 | 0.35191 ± 0.00228 |

### DBSCAN benchmark, new work for Phase 3

The original project uses K-Means. For this benchmark, both algorithms use the same 100 standardized income and spending observations. DBSCAN’s 0.875 silhouette uses only 18 non-noise customers, so it is not comparable to K-Means’ 0.444 across all 100 customers. The fairer comparison uses DBSCAN settings that cluster 96–98 customers, where its silhouette is 0.22–0.23. Silhouette favours compact, round clusters, which biases this comparison towards K-Means.

| eps | Minimum samples | Clusters | Noise fraction | Silhouette excluding noise |
|---:|---:|---:|---:|---:|
| 0.25 | 3 | 8 | 0.56 | 0.71038 |
| 0.25 | 5 | 2 | 0.82 | 0.87503 |
| 0.5 | 3 | 2 | 0.02 | 0.22176 |
| 0.5 | 5 | 2 | 0.04 | 0.22634 |
| 0.75 | 3 | 1 | 0.00 | Undefined (one cluster) |
| 0.75 | 5 | 1 | 0.00 | Undefined (one cluster) |
| 1.0 | 3 | 1 | 0.00 | Undefined (one cluster) |
| 1.0 | 5 | 1 | 0.00 | Undefined (one cluster) |

Verified that integer n_init controls the initialization count, silhouette requires at least two labels and fewer labels than observations, and DBSCAN labels noise as −1. These rules govern the feasible sweep and the benchmark's noise exclusion. [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) · [Silhouette](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) · [DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)

The analyze endpoint takes one file and one JSON-encoded text field named config in a multipart request. Its limits and in-memory parsing match validation. [FastAPI forms and files](https://fastapi.tiangolo.com/tutorial/request-forms-and-files/)

## Phase 4 personas and assignment

Each centroid is compared with the mean and population standard deviation of its training features, including when robust scaling was used for clustering. A feature at least 0.35 standard deviations above or below its mean is labelled high or low. On the 100-row default data at k=4, the enthusiastic spenders’ income is 0.39 standard deviations below average and their spending is 0.93 above. At k=5 the active spenders’ income is only 0.17 below average while spending is 0.89 above. The 0.35 cutoff distinguishes these two profiles. It is a naming choice and has no effect on assignment.

Recognized income and spending combinations receive friendly names. The youngest group can qualify as young trendsetters if age is low and spending is high. Other groups use their two most extreme standardized features, or Mainstream when all features are near average. Name collisions are resolved using the actual centroid values, starting with the feature whose standardized values differ most across the colliding groups. Binary features are described using category shares. The warning threshold uses the exact share of usable rows, strictly below 5%.

The JSON bundle records feature order, category encodings, fitted scaling parameters, training ranges, scaled centroids and personas. Prediction uses Euclidean distance in those scaled coordinates. Separation is 1 − nearest distance / second-nearest distance. It is a distance gap, not a probability. Equal distances give zero separation, with the lower centroid index selected on a tie. Numeric values more than 10% of the observed training span beyond either endpoint trigger a warning. For example, a training range of 0–10 triggers a warning above 11 or below −1. [scikit-learn KMeans prediction](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)

Export retains the original fields of the rows used by the fit, including the source values where median imputation was applied. Existing cluster or persona columns receive a source_ prefix, repeated as needed to preserve every input column. The endpoint returns the CSV in memory. [FastAPI response media types](https://fastapi.tiangolo.com/advanced/custom-response/)

### Local analysis timing

Two local in-process HTTP runs of the complete multipart endpoint took 1.51 s each on the 100-row default CSV (recommended k=3), and 46.15 s and 43.05 s on the same 5,000-row synthetic CSV (recommended k=4). Each run started with the default CSV and then submitted the synthetic CSV. Timings include intake, fitting, scoring and response serialization. They exclude network transit and deployment startup. The synthetic data used NumPy default_rng(42), 5,000 uniform income draws from 15 to 140 followed by 5,000 integer spending draws from 1 through 100. Both runs used the default analysis config and one OpenMP and OpenBLAS thread.

A complete sweep uses 9 candidate values of k and 10 seeds, giving 90 fitted K-Means estimators with 10 initializations each. Analysis reuses the selected fit for assignments, persona descriptions and the bundle. Export with explicit k uses one estimator. Automatic export needs only the 9 base-seed fits used in the recommendation. Prediction fits zero estimators.

## Phase 4b performance and API split

The old slider request ran 90 K-Means fits and 90 full-data silhouettes, regardless of k. Before editing the implementation, we timed the existing analyze handler at k=3 with one OpenMP and one OpenBLAS thread. These disjoint wall-clock measurements used the bundled CSV and the Phase 4 synthetic data generator. The additional 81 seeds accounted for 1.117 s on the small dataset and 34.173 s on the large one.

| Original handler, seconds | 100 rows | 5,000 rows |
|---|---:|---:|
| CSV intake and cleaning | 0.017 | 0.037 |
| Nine base-seed K-Means fits | 0.132 | 0.312 |
| Nine base-seed silhouettes | 0.016 | 3.725 |
| Additional 81 stability fits | 0.972 | 2.914 |
| Additional 81 stability silhouettes | 0.145 | 31.258 |
| PCA | 0.001 | 0.001 |
| Total including scaling, profiles and other work | 1.314 | 38.270 |

A fixed-k analysis now fits once. Explicitly requesting stability uses 10 fits at that k. A full sweep with nine candidates takes 18 fits, scoring each base model and then the other nine seeds of the recommended model. Automatic analysis uses the same sweep and retains the winning fit. The recommendation still selects the smallest k within 0.02 of the highest base silhouette. Automatic export uses the same base scores.

Through 2,000 usable rows, silhouette uses every row. Above that threshold we call silhouette_score with sample_size=2000 and random_state=42 independently of the fit seed. For 5,000 rows this reduces the pairwise scoring problem from 25 million pairs to 4 million. Fitting, inertia and assignment still use every usable row. If the random sample contains only one label, we reserve the first shuffled row of every label and fill the remaining sample from the same shuffled order. Responses that score a sample include a warning. [scikit-learn silhouette_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)

| Complete multipart request, seconds | 100 rows | 5,000 rows |
|---|---:|---:|
| Before · analyze at k=3 including full sweep and stability | 1.068 | 38.508 |
| After · analyze at k=3 | 0.097 | 0.142 |
| After · sweep with recommended-k stability | 0.194 | 1.706 |
| After · automatic analyze including sweep and stability | 0.189 | 1.650 |

These are separate local HTTPX ASGI requests, including response serialization, with one thread per numerical library. Each timing is a single observation. The original backend provided its sweep through analyze. Small differences across the two new sweep routes reflect run-to-run variation.

The deployment budget assumes the Vercel Hobby plan with Fluid Compute enabled for this course project. Its Python function duration is 300 s by default and at maximum. Half the limit is 150 s. At the existing caps of 10,000 rows and 128 features, we submitted a 3,712,609-byte CSV with integer values from 0 through 99 across all 128 columns. Automatic analysis took 44.83 s. Analysis at k=10 with ten-seed stability took 41.48 s. The slower observation used 30% of the half-limit budget, so the 10,000-row cap is retained. These measurements cover local execution on the test inputs. Deployment latency and cold starts remain unmeasured. [Vercel Functions duration limits](https://vercel.com/docs/functions/limitations#max-duration)

## Phase 5a-i frontend

The App Router root layout holds one in-memory client session across Home, Dataset and Results. The client defaults to relative `/api`. In development, Next.js rewrites that prefix to FastAPI on loopback port 8000. An absolute `NEXT_PUBLIC_API_URL` including the API prefix selects another backend. The webpack build uses local assets and the pinned frontend lockfile. [Next.js App Router installation](https://nextjs.org/docs/app/getting-started/installation) · [Next.js external rewrites](https://nextjs.org/docs/app/api-reference/config/next-config-js/rewrites)

FastAPI response models publish the validation, sweep, analysis and bundle fields in OpenAPI. The multipart config carries its JSON content schema. The frontend generates its client types from these schemas. A manually edited column mapping travels with the selected features through validation, analysis and export. The Results slider waits 300 ms after the last change before requesting an explicit k. Seed stability stays labelled with the recommended k measured by the sweep. [FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/)

## Phase 5a-ii prediction and charts

Prediction uses the latest in-memory model bundle. Numeric sliders use the observed range, with editable numeric fields for values beyond that range. The form flags any value outside the observed range and displays the API warnings returned on submission. Categories use the bundle’s original labels.

Analysis adds `points[].values`, an ordered array of cleaned, unscaled values aligned with the top-level `features` list. Encoded categories use their numeric codes. The existing PCA coordinates and cluster assignments remain available. Results use the original axes and mark fitted centroids for two features. With three or more features, the axes report each principal component’s explained variance. Both k charts mark the selected and recommended values. The silhouette chart uses a zero baseline. [Recharts reference markers](https://recharts.github.io/en-US/api/ReferenceDot/) · [Recharts axis domains](https://recharts.github.io/en-US/api/YAxis/)

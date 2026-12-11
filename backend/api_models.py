"""Public response shapes used to generate the frontend API types."""

from pydantic import BaseModel

from backend.core.bundle import ModelBundle


class ColumnStats(BaseModel):
    dtype: str
    missing: int
    unique: int
    invalid_numeric: int
    outliers: int
    is_id: bool


class ValidationReport(BaseModel):
    valid: bool
    row_count: int
    columns: dict[str, ColumnStats]
    suggested_mapping: dict[str, str | None]
    issues: list[str]
    features: list[str]
    usable_rows: int
    dropped_rows: int
    imputed_values: int
    categories: dict[str, list[str]]
    duplicate_rows: int
    outlier_rows: int
    scaler_options: list[str]
    preview: list[dict[str, str | None]]


class Metrics(BaseModel):
    inertia: float
    silhouette: float


class Candidate(Metrics):
    k: int


class Stability(BaseModel):
    silhouette_mean: float
    silhouette_std: float


class SweepResult(BaseModel):
    k_sweep: list[Candidate]
    k_recommended: int
    stability: Stability
    warnings: list[str]


class Cluster(BaseModel):
    id: int
    size: int
    share: float
    raw_centroid: dict[str, float]
    z_score_centroid: dict[str, float]
    persona: str
    description: str


class Point(BaseModel):
    pc1: float
    pc2: float
    cluster: int
    values: list[float]


class AnalysisResult(BaseModel):
    k: int
    features: list[str]
    metrics: Metrics
    stability: Stability | None
    k_sweep: list[Candidate]
    k_recommended: int | None
    points: list[Point]
    clusters: list[Cluster]
    pca_explained_variance: list[float]
    model_bundle: ModelBundle
    categories: dict[str, list[str]]
    warnings: list[str]


class PredictionResult(BaseModel):
    cluster: int
    persona: str
    distances: list[float]
    separation: float
    warnings: list[str]

"""Stateless API entry point."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from backend.api_models import AnalysisResult, PredictionResult, SweepResult, ValidationReport
from backend.core.bundle import ModelBundle, apply_bundle
from backend.core.evaluation import analyze_features, cluster_profiles, fit_selection, sweep_features
from backend.core.schema import MAX_FILE_BYTES, IntakeLimitError, prepare_dataset, read_csv, suggest_mapping, validate

MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64_000

RoleMapping = dict[Literal["income", "spending", "age", "gender"], str | None]

app = FastAPI()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report liveness without loading customer data or fitting a model."""
    return {"status": "ok"}


class CsvResponse(Response):
    media_type = "text/csv"


@app.get("/api/sample", response_class=CsvResponse)
def sample_dataset() -> Response:
    path = Path(__file__).resolve().parent / "data" / "default_dataset.csv"
    return CsvResponse(path.read_bytes())


class MemoryFormParser(MultiPartParser):
    """Keep all accepted multipart data below the disk-spooling threshold."""

    spool_max_size = MAX_REQUEST_BYTES


@asynccontextmanager
async def csv_upload(request: Request, *, config_field: bool = False):
    """Read one bounded in-memory upload and translate intake errors for both routes."""
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise HTTPException(415, "Upload a CSV as the multipart file field.")

    async def bounded_body():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise HTTPException(413, f"Upload requests may contain at most {MAX_REQUEST_BYTES:,} bytes.")
            yield chunk

    parser = MemoryFormParser(request.headers, bounded_body(), max_files=1, max_fields=int(config_field))
    try:
        form = await parser.parse()
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(422, "Include the CSV in a multipart field named file.")
            payload = await upload.read()
            config = form.get("config")
        finally:
            await form.close()
    except MultiPartException as exc:
        raise HTTPException(400, "Invalid multipart upload. Include one CSV file.") from exc

    try:
        yield payload, config
    except IntakeLimitError as exc:
        raise HTTPException(413, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def upload_schema(config_field: bool = False) -> dict:
    properties = {"file": {"type": "string", "format": "binary"}}
    if config_field:
        properties["config"] = {"type": "string", "contentMediaType": "application/json",
                                "contentSchema": AnalysisConfig.model_json_schema()}
    schema = {"type": "object", "required": list(properties), "properties": properties}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": schema}}}}


@app.post("/api/validate", response_model=ValidationReport, openapi_extra=upload_schema())
async def validate_upload(
    request: Request,
    features: Annotated[list[str] | None, Query()] = None,
    missing: Literal["drop", "median"] = "drop",
    categorical_columns: Annotated[list[str] | None, Query()] = None,
    mapping: str | None = None,
) -> dict:
    """Validate a multipart CSV with optional repeated feature query parameters."""
    async with csv_upload(request) as (payload, _):
        roles = TypeAdapter(RoleMapping).validate_json(mapping) if mapping else None
        return await run_in_threadpool(lambda: validate(read_csv(payload), features, missing, categorical_columns, roles))


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: list[str] | None = None
    categorical_columns: list[str] = Field(default_factory=list)
    missing: Literal["drop", "median"] = "drop"
    scaler: Literal["standard", "robust"] = "standard"
    seed: int = Field(default=42, ge=0, lt=2**32)
    k: int | None = None
    include_stability: bool = False
    mapping: RoleMapping | None = None


def prepare_csv(payload: bytes, config: AnalysisConfig):
    data = read_csv(payload)
    features = config.features
    if features is None:
        roles = suggest_mapping(list(data.columns)) | (config.mapping or {})
        if roles["income"] and roles["spending"]:
            features = [roles["income"], roles["spending"]]
    report, cleaned = prepare_dataset(data, features, config.missing, config.categorical_columns, config.mapping)
    if not report["valid"]:
        raise ValueError(" ".join(report["issues"]))
    return data, report, cleaned


def analyze_csv(payload: bytes, config: AnalysisConfig) -> dict:
    _, report, cleaned = prepare_csv(payload, config)
    result = analyze_features(cleaned, config.k, config.scaler, config.seed, report["categories"],
                              config.include_stability, config.mapping)
    result["warnings"].extend(report["issues"])
    result["categories"] = report["categories"]
    return result


@asynccontextmanager
async def configured_upload(request: Request):
    async with csv_upload(request, config_field=True) as (payload, config_json):
        if not isinstance(config_json, str):
            raise HTTPException(422, "Include a config field containing a JSON object.")
        try:
            config = AnalysisConfig.model_validate_json(config_json)
        except ValidationError as exc:
            detail = exc.errors(include_input=False, include_url=False)
            raise HTTPException(422, detail) from exc
        yield payload, config


@app.post("/api/analyze", response_model=AnalysisResult, openapi_extra=upload_schema(config_field=True))
async def analyze_upload(request: Request) -> dict:
    """Analyze a CSV using a JSON config supplied as a multipart text field."""
    async with configured_upload(request) as (payload, config):
        return await run_in_threadpool(analyze_csv, payload, config)


def sweep_csv(payload: bytes, config: AnalysisConfig) -> dict:
    if config.k is not None:
        raise ValueError("Omit k for a sweep. Use /api/analyze to fit a specific k.")
    _, report, cleaned = prepare_csv(payload, config)
    result = sweep_features(cleaned, config.scaler, config.seed)
    result["warnings"].extend(report["issues"])
    return result


@app.post("/api/sweep", response_model=SweepResult, openapi_extra=upload_schema(config_field=True))
async def sweep_upload(request: Request) -> dict:
    """Recommend k and measure ten-seed stability at that k."""
    async with configured_upload(request) as (payload, config):
        return await run_in_threadpool(sweep_csv, payload, config)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_bundle: ModelBundle
    customer: dict


@app.post("/api/predict", response_model=PredictionResult)
def predict(request: PredictionRequest) -> dict:
    try:
        return apply_bundle(request.model_bundle, request.customer)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(422, str(exc)) from exc


def export_csv(payload: bytes, config: AnalysisConfig) -> str:
    data, report, cleaned = prepare_csv(payload, config)
    selection = fit_selection(cleaned, config.k, config.scaler, config.seed)
    transform, model = selection.transform, selection.model
    clusters = cluster_profiles(cleaned, report["categories"], transform, model, config.mapping)
    rows = data.loc[cleaned.index].copy()
    for name, values in (("cluster", model.labels_), ("persona", [clusters[i]["persona"] for i in model.labels_])):
        if name in rows:
            original = "source_" + name
            while original in rows:
                original = "source_" + original
            rows.rename(columns={name: original}, inplace=True)
        rows[name] = values
    return rows.to_csv(index=False)


@app.post("/api/export", openapi_extra=upload_schema(config_field=True), response_class=CsvResponse)
async def export_upload(request: Request) -> Response:
    async with configured_upload(request) as (payload, config):
        csv = await run_in_threadpool(export_csv, payload, config)
        return Response(csv, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="segments.csv"'})

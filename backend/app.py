"""Stateless API entry point."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from backend.core.evaluation import analyze_features
from backend.core.schema import MAX_FILE_BYTES, IntakeLimitError, prepare_dataset, read_csv, suggest_mapping, validate

MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64_000

app = FastAPI()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report liveness without loading customer data or fitting a model."""
    return {"status": "ok"}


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
        properties["config"] = {"type": "string", "description": "Analysis options as a JSON object"}
    schema = {"type": "object", "required": list(properties), "properties": properties}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": schema}}}}


@app.post("/api/validate", openapi_extra=upload_schema())
async def validate_upload(
    request: Request,
    features: Annotated[list[str] | None, Query()] = None,
    missing: Literal["drop", "median"] = "drop",
    categorical_columns: Annotated[list[str] | None, Query()] = None,
) -> dict:
    """Validate a multipart CSV with optional repeated feature query parameters."""
    async with csv_upload(request) as (payload, _):
        return await run_in_threadpool(lambda: validate(read_csv(payload), features, missing, categorical_columns))


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: list[str] | None = None
    categorical_columns: list[str] = Field(default_factory=list)
    missing: Literal["drop", "median"] = "drop"
    scaler: Literal["standard", "robust"] = "standard"
    seed: int = Field(default=42, ge=0, lt=2**32)
    k: int | None = None


def analyze_csv(payload: bytes, config: AnalysisConfig) -> dict:
    data = read_csv(payload)
    features = config.features
    if features is None:
        roles = suggest_mapping(list(data.columns))
        if roles["income"] and roles["spending"]:
            features = [roles["income"], roles["spending"]]
    report, cleaned = prepare_dataset(data, features, config.missing, config.categorical_columns)
    if not report["valid"]:
        raise ValueError(" ".join(report["issues"]))
    result = analyze_features(cleaned, config.k, config.scaler, config.seed)
    result["warnings"].extend(report["issues"])
    result["categories"] = report["categories"]
    return result


@app.post("/api/analyze", openapi_extra=upload_schema(config_field=True))
async def analyze_upload(request: Request) -> dict:
    """Analyze a CSV using a JSON config supplied as a multipart text field."""
    async with csv_upload(request, config_field=True) as (payload, config_json):
        if not isinstance(config_json, str):
            raise HTTPException(422, "Include a config field containing a JSON object.")
        try:
            config = AnalysisConfig.model_validate_json(config_json)
        except ValidationError as exc:
            detail = exc.errors(include_input=False, include_url=False)
            raise HTTPException(422, detail) from exc
        return await run_in_threadpool(analyze_csv, payload, config)

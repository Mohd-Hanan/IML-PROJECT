"""Stateless API entry point."""

from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from backend.core.schema import MAX_FILE_BYTES, IntakeLimitError, read_csv, validate

MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64_000

app = FastAPI()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report liveness without loading customer data or fitting a model."""
    return {"status": "ok"}


class MemoryFormParser(MultiPartParser):
    """Keep all accepted multipart data below the disk-spooling threshold."""

    spool_max_size = MAX_REQUEST_BYTES


@app.post("/api/validate", openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"],
        "properties": {"file": {"type": "string", "format": "binary"}},
    }}}}
})
async def validate_upload(
    request: Request,
    features: Annotated[list[str] | None, Query()] = None,
    missing: Literal["drop", "median"] = "drop",
) -> dict:
    """Validate a multipart CSV with optional repeated feature query parameters."""
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise HTTPException(415, "Upload a CSV as the multipart file field.")

    async def bounded_body():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise HTTPException(413, f"Upload requests may contain at most {MAX_REQUEST_BYTES:,} bytes.")
            yield chunk

    parser = MemoryFormParser(request.headers, bounded_body(), max_files=1, max_fields=0)
    try:
        form = await parser.parse()
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(422, "Include the CSV in a multipart field named file.")
            payload = await upload.read()
        finally:
            await form.close()
    except MultiPartException as exc:
        raise HTTPException(400, "Invalid multipart upload. Include one CSV file.") from exc

    try:
        return await run_in_threadpool(lambda: validate(read_csv(payload), features, missing))
    except IntakeLimitError as exc:
        raise HTTPException(413, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

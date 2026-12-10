"""Stateless API entry point."""

from fastapi import FastAPI

app = FastAPI()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report liveness without loading customer data or fitting a model."""
    return {"status": "ok"}

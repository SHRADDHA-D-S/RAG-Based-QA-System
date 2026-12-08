"""FastAPI application entry point."""

import logging

from fastapi import FastAPI

from app.routes.document_routes import (
    public_router,
    router as document_router,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("app").setLevel(logging.INFO)
logging.getLogger("scripts").setLevel(logging.INFO)


app = FastAPI(
    title="RAG Document Processing API",
    description="Upload documents, parse using Docling and generate chunks",
    version="1.0.0",
)

app.include_router(document_router)
app.include_router(public_router)


@app.get("/")
def health_check() -> dict[str, str]:
    """Return the service health status."""
    return {
        "status": "running",
        "message": "RAG Document Processing API is working",
    }


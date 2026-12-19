from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.services.detector import SmishingDetectorService

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000,null",
)
allow_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
allow_credentials = "*" not in allow_origins

app = FastAPI(
    title="Indic Smishing Guard API",
    version="1.0.0",
    description="Adversarially robust and explainable hybrid smishing detection API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = SmishingDetectorService()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False, response_model=None)
def serve_workbench() -> FileResponse | JSONResponse:
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse({"status": "ok", "docs": "/docs"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="4" fill="#0c0d10"/>'
        '<path d="M16 5l9 4v7c0 6-3.8 10.6-9 12-5.2-1.4-9-6-9-12V9l9-4z" '
        'fill="none" stroke="#d94e28" stroke-width="2.5"/>'
        "</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": detector.model_loaded,
        "artifacts_dir": str(detector.artifacts_dir),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    return detector.analyze(req)


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return detector.get_metrics()
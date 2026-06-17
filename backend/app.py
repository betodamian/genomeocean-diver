"""
GenomeOcean Diver — FastAPI backend.

Exposes the analysis pipeline as a JSON API and serves the single-page frontend.

Run:
    cd genomeocean-diver
    pip install -r backend/requirements.txt
    uvicorn backend.app:app --reload --port 8000
    # then open http://localhost:8000
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import composition_origin as comp
from .pipeline.analyze import DEFAULT_COMPLETION_BP, MAX_LEN, MIN_LEN, analyze
from .pipeline.annotator import active_model, active_provider

app = FastAPI(title="GenomeOcean Diver", version="0.1.0")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class AnalyzeRequest(BaseModel):
    sequence: str = Field(..., description="DNA in ACGT format (other characters are ignored).")
    generate: bool = Field(True, description="Whether to auto-complete the DNA forward.")
    completion_bp: int = Field(DEFAULT_COMPLETION_BP, ge=0, le=900,
                               description="Approximate length of DNA to auto-complete.")


@app.get("/api/health")
def health() -> dict:
    real_model = os.environ.get("DIVER_USE_REAL_MODEL", "").strip() in ("1", "true", "yes")
    return {
        "status": "ok",
        "llm_provider": active_provider() or "none",
        "llm_model": active_model(),
        "real_genomeocean_model": real_model,
        "composition_origin": comp.panel_available(),
        "limits": {"min_bp": MIN_LEN, "max_bp": MAX_LEN},
    }


@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    try:
        result = analyze(
            raw_sequence=req.sequence,
            generate=req.generate,
            completion_bp=req.completion_bp,
        )
        return result
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception as exc:  # pragma: no cover - safety net
        return JSONResponse(status_code=500, content={"error": f"Internal error: {exc}"})


# Serve the frontend at the root. Registered AFTER the API routes so /api/* wins.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)

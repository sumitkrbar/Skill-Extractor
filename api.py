"""
Skills Extraction Pipeline – REST API
======================================
POST /extract   →  Upload a JD file (PDF / DOCX / TXT) and receive structured
                   skills extraction results as JSON.
GET  /health    →  Liveness / readiness check.
"""

import sys
import os
import json
import time
import uuid
import shutil
import traceback
import logging
from pathlib import Path
from contextlib import asynccontextmanager

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import SKIP_SECTIONS, BASE_DIR, OUTPUT_DIR
from pipeline.stage0_preprocess import preprocess_jd
from pipeline.stage1_chunking import chunk_jd
from pipeline.stage2_extraction import extract_explicit_entities
from pipeline.stage3_validation import run_stage3
from pipeline.stage4_normalization import run_stage4
from pipeline.stage5_semantic_mapping import run_stage5
from pipeline.stage6_7_aggregation import aggregate_and_format

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("skills_api")

# ── Constants ────────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 20
UPLOAD_DIR = BASE_DIR / "_uploads"
API_OUTPUT_DIR = OUTPUT_DIR / "api_response"

# ── Lifespan (startup / shutdown) ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the temp upload directory on startup, clean up on shutdown."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Upload directory ready: %s", UPLOAD_DIR)
    yield
    # Cleanup any leftover temp files on shutdown
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
        logger.info("Cleaned up upload directory.")


# ── App creation ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Skills Extraction API",
    description=(
        "Upload a Job Description (PDF, DOCX, or TXT) and receive structured "
        "skills and competency extraction results."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins for local development – tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all handler so no unhandled error leaks raw tracebacks."""
    logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    logger.debug(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "type": "InternalServerError",
                "message": "An unexpected error occurred while processing your request.",
                "detail": str(exc),
            },
            "data": None,
        },
    )


# ── Helpers ──────────────────────────────────────────────────────────────────
def _validate_file(file: UploadFile) -> None:
    """Validate uploaded file type and basic sanity checks."""
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error": {
                    "type": "ValidationError",
                    "message": "No filename provided with the upload.",
                },
                "data": None,
            },
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail={
                "success": False,
                "error": {
                    "type": "UnsupportedFileType",
                    "message": (
                        f"File type '{ext}' is not supported. "
                        f"Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                    ),
                },
                "data": None,
            },
        )


def _save_upload(file: UploadFile) -> Path:
    """Persist the upload to a unique temp path and return it."""
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    dest = UPLOAD_DIR / unique_name
    try:
        with open(dest, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "error": {
                    "type": "FileWriteError",
                    "message": f"Failed to save uploaded file: {e}",
                },
                "data": None,
            },
        )

    # Size check (after write so we have the actual bytes on disk)
    size_mb = dest.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=413,
            detail={
                "success": False,
                "error": {
                    "type": "FileTooLarge",
                    "message": (
                        f"File size ({size_mb:.1f} MB) exceeds the "
                        f"{MAX_FILE_SIZE_MB} MB limit."
                    ),
                },
                "data": None,
            },
        )

    return dest


def _run_pipeline(file_path: Path) -> dict:
    """Execute the full 7-stage extraction pipeline synchronously."""
    logger.info("Stage 0 – Preprocessing  (%s)", file_path.name)
    sections = preprocess_jd(file_path, SKIP_SECTIONS)

    logger.info("Stage 1 – Chunking")
    chunks = chunk_jd(sections)

    full_text = " ".join(c["text"] for c in chunks)

    if not full_text.strip():
        raise ValueError(
            "No readable text could be extracted from the uploaded file. "
            "The file may be empty, image-only, or corrupted."
        )

    logger.info("Stage 2 – LLM Extraction")
    llm_output = extract_explicit_entities(full_text)

    logger.info("Stage 3 – Validation & SkillNER Recovery")
    validated = run_stage3(llm_output, full_text)

    logger.info("Stage 4 – Normalization (ESCO)")
    normalized = run_stage4(validated.get("validated_skills", []))

    logger.info("Stage 5 – Semantic Mapping (BI)")
    mapped = run_stage5(chunks)

    logger.info("Stage 6 & 7 – Aggregation & Evidence")
    result = aggregate_and_format(file_path, sections, chunks, validated, normalized, mapped)

    return result


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Simple liveness probe."""
    return {"status": "healthy", "service": "skills-extraction-api"}


@app.post("/extract")
async def extract_skills(file: UploadFile = File(..., description="JD file (PDF / DOCX / TXT)")):
    """
    Accept a Job Description file upload. Run the full extraction pipeline and
    return JSON with technical skills, behavioral competencies, and metadata.
    """
    # 1. Validate
    _validate_file(file)

    # 2. Save to temp location
    saved_path = _save_upload(file)
    start_time = time.time()

    try:
        # 3. Run pipeline
        result = _run_pipeline(saved_path)
        elapsed = round(time.time() - start_time, 2)

        # 4. Save result to output/api_response/
        API_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        original_stem = Path(file.filename).stem
        out_file = API_OUTPUT_DIR / f"{original_stem}_result.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Result saved to %s", out_file)

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "error": None,
                "data": result,
                "saved_to": str(out_file),
                "processing_time_seconds": elapsed,
            },
        )

    except ValueError as ve:
        # Known processing errors (e.g. empty text)
        logger.warning("Pipeline ValueError: %s", ve)
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": {
                    "type": "ProcessingError",
                    "message": str(ve),
                },
                "data": None,
            },
        )

    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        logger.debug(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": {
                    "type": "PipelineError",
                    "message": "The extraction pipeline encountered an error.",
                    "detail": str(e),
                },
                "data": None,
            },
        )

    finally:
        # Always clean up the temp file
        saved_path.unlink(missing_ok=True)


# ── Run with `python api.py` for quick dev usage ────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

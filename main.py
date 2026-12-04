
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Existing video analysis module
from app.video_analyzer import analyze_video

# New deepfake detection module
from app.deepfake_detector import analyze_deepfake_video


# ------------------------------------------------
# FASTAPI APPLICATION
# ------------------------------------------------

app = FastAPI(
    title="DeepGuard AI Video Forensics",
    version="1.0.0"
)


# ------------------------------------------------
# CORS CONFIGURATION
# ------------------------------------------------

origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in origins],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# ------------------------------------------------
# UPLOAD CONFIGURATION
# ------------------------------------------------

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm"
}


# ------------------------------------------------
# STATIC FILES
# ------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# ------------------------------------------------
# HOME PAGE
# ------------------------------------------------

@app.get("/")
async def home():
    return FileResponse("static/index.html")


# ------------------------------------------------
# HEALTH CHECK
# ------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "project": "DeepGuard AI Video Forensics",
        "version": "1.0.0"
    }


# ------------------------------------------------
# NEW: DEEPFAKE DETECTION PAGE
# ------------------------------------------------

@app.get("/video-deepfake")
async def video_deepfake_page():
    return FileResponse("static/video-deepfake.html")


# ------------------------------------------------
# NEW: DEEPFAKE VIDEO ANALYSIS API
# ------------------------------------------------

@app.post("/api/video-deepfake/analyze")
async def video_deepfake_analyze(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
            dir="uploads"
        ) as temp_file:

            temp_path = temp_file.name
            size = 0

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                size += len(chunk)

                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds maximum upload size."
                    )

                temp_file.write(chunk)

        result = analyze_deepfake_video(temp_path)

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()

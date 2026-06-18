"""
Nepali Video/Audio Transcription FastAPI App
==============================================

Accepts a YouTube URL or an uploaded video/audio file, transcribes Nepali
speech using a fine-tuned Whisper model, optionally performs OCR on sampled
video frames, and returns a plain-text transcript.
"""

import asyncio
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("nepali-transcriber")

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
TMP_ROOT = Path("/tmp/nepali-transcriber")
TMP_ROOT.mkdir(parents=True, exist_ok=True)

WHISPER_MODEL_ID = "Dragneel/whisper-small-nepali"
EASYOCR_LANGS = ["ne", "en"]  # Nepali + English (Latin-script text often appears too)

ALLOWED_UPLOAD_SUFFIXES = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm",  # video
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg",  # audio
}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500MB safety cap

# In-memory registry of completed jobs -> transcript text (for the download route).
# Fine for a single-instance deployment; not meant to survive restarts.
JOB_RESULTS: dict[str, str] = {}

# Models are loaded once at startup and shared across requests.
ML_MODELS: dict[str, object] = {}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_whisper_pipeline():
    """Loads the fine-tuned Nepali Whisper model via transformers pipeline."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    logger.info("Loading Whisper model '%s' (device=%s)...", WHISPER_MODEL_ID, device)
    asr = pipeline(
        task="automatic-speech-recognition",
        model=WHISPER_MODEL_ID,
        device=device,
        chunk_length_s=30,
        stride_length_s=5,
    )
    logger.info("Whisper model loaded.")
    return asr


def _load_easyocr_reader():
    """Loads the EasyOCR reader for Nepali + English text."""
    import easyocr

    logger.info("Loading EasyOCR reader for languages: %s ...", EASYOCR_LANGS)
    reader = easyocr.Reader(EASYOCR_LANGS, gpu=False)
    logger.info("EasyOCR reader loaded.")
    return reader


def get_whisper():
    if "whisper" not in ML_MODELS:
        ML_MODELS["whisper"] = _load_whisper_pipeline()
    return ML_MODELS["whisper"]


def get_ocr_reader():
    if "ocr" not in ML_MODELS:
        ML_MODELS["ocr"] = _load_easyocr_reader()
    return ML_MODELS["ocr"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the Whisper model eagerly at startup so the first request isn't slow.
    # EasyOCR is loaded lazily on first use of "video_plus_audio" mode, since
    # many requests will be audio-only and we want to save memory/startup time.
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_whisper)
    yield
    ML_MODELS.clear()


app = FastAPI(title="Nepali Transcriber", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ---------------------------------------------------------------------------
# Core processing functions
# ---------------------------------------------------------------------------

def download_youtube_media(url: str, output_dir: Path) -> Path:
    """Downloads the best available audio track from a YouTube URL using yt-dlp.

    Returns the path to the downloaded audio file.
    """
    import yt_dlp

    output_template = str(output_dir / "source.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        raise ValueError(f"Could not download from the provided URL: {exc}") from exc

    candidates = list(output_dir.glob("source.*"))
    if not candidates:
        raise ValueError("Download completed but no output file was found.")
    return candidates[0]


def download_youtube_video(url: str, output_dir: Path) -> Path:
    """Downloads a video (with audio) from YouTube, used for video_plus_audio mode
    so we have frames available for OCR in addition to the audio track."""
    import yt_dlp

    output_template = str(output_dir / "source_video.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4][height<=480]+bestaudio/best[ext=mp4]/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        raise ValueError(f"Could not download from the provided URL: {exc}") from exc

    candidates = list(output_dir.glob("source_video.*"))
    if not candidates:
        raise ValueError("Download completed but no video file was found.")
    return candidates[0]


def extract_audio_with_ffmpeg(input_path: Path, output_dir: Path) -> Path:
    """Extracts a 16kHz mono WAV audio track from any video/audio file via ffmpeg."""
    import subprocess

    output_path = output_dir / "audio.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-ar", "16000",
        "-ac", "1",
        "-vn",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not output_path.exists():
        raise ValueError(f"ffmpeg failed to extract audio: {result.stderr[-500:]}")
    return output_path


def transcribe_audio(audio_path: Path) -> str:
    """Transcribes Nepali speech from an audio file using the fine-tuned Whisper model."""
    asr = get_whisper()
    result = asr(str(audio_path), return_timestamps=False)
    text = result.get("text", "") if isinstance(result, dict) else str(result)
    return text.strip()


def extract_text_from_frames(video_path: Path, num_frames: int = 10) -> str:
    """Samples frames evenly across the video and runs OCR on each, using EasyOCR.

    Returns the deduplicated, concatenated OCR text found across all frames.
    """
    import cv2

    reader = get_ocr_reader()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file for frame extraction.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return ""

    sample_count = min(num_frames, total_frames)
    frame_indices = [
        int(i * total_frames / sample_count) for i in range(sample_count)
    ]

    seen_lines: list[str] = []
    seen_set: set[str] = set()

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        try:
            ocr_results = reader.readtext(frame, detail=0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR failed on frame %d: %s", idx, exc)
            continue
        for line in ocr_results:
            cleaned = line.strip()
            if cleaned and cleaned not in seen_set:
                seen_set.add(cleaned)
                seen_lines.append(cleaned)

    cap.release()
    return "\n".join(seen_lines)


def process_audio_only(source_path: Path, work_dir: Path) -> str:
    """Orchestrates audio-only transcription: extract audio, transcribe."""
    audio_path = extract_audio_with_ffmpeg(source_path, work_dir)
    transcript = transcribe_audio(audio_path)
    return transcript


def process_video_plus_audio(source_path: Path, work_dir: Path) -> str:
    """Orchestrates combined transcription + OCR, returning a combined transcript."""
    audio_path = extract_audio_with_ffmpeg(source_path, work_dir)
    transcript = transcribe_audio(audio_path)
    ocr_text = extract_text_from_frames(source_path)

    parts = ["=== Speech Transcript ===", transcript or "(no speech detected)"]
    if ocr_text:
        parts += ["", "=== On-screen Text (OCR) ===", ocr_text]
    return "\n".join(parts)


def cleanup_temp_files(directory: Path) -> None:
    """Removes a job's temporary working directory, ignoring missing files."""
    shutil.rmtree(directory, ignore_errors=True)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/process", response_class=HTMLResponse)
async def process(
    request: Request,
    source_type: str = Form(...),
    mode: str = Form(...),
    youtube_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = None,
):
    if source_type not in {"url", "upload"}:
        raise HTTPException(status_code=400, detail="Invalid source type.")
    if mode not in {"audio_only", "video_plus_audio"}:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    job_id = str(uuid.uuid4())
    work_dir = TMP_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # --- Acquire the source media ---
        if source_type == "url":
            if not youtube_url or not youtube_url.strip():
                raise HTTPException(status_code=400, detail="Please provide a YouTube URL.")
            loop = asyncio.get_event_loop()
            if mode == "video_plus_audio":
                source_path = await loop.run_in_executor(
                    None, download_youtube_video, youtube_url.strip(), work_dir
                )
            else:
                source_path = await loop.run_in_executor(
                    None, download_youtube_media, youtube_url.strip(), work_dir
                )
        else:
            if file is None or not file.filename:
                raise HTTPException(status_code=400, detail="Please upload a file.")
            suffix = Path(file.filename).suffix.lower()
            if suffix not in ALLOWED_UPLOAD_SUFFIXES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{suffix}'. Please upload a common video or audio file.",
                )
            source_path = work_dir / f"upload{suffix}"
            size = 0
            with open(source_path, "wb") as out_f:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=400, detail="File too large (limit 500MB).")
                    out_f.write(chunk)

        # --- Process (run blocking ML work in a thread) ---
        loop = asyncio.get_event_loop()
        if mode == "audio_only":
            transcript = await loop.run_in_executor(
                None, process_audio_only, source_path, work_dir
            )
        else:
            transcript = await loop.run_in_executor(
                None, process_video_plus_audio, source_path, work_dir
            )

        JOB_RESULTS[job_id] = transcript

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "transcript": transcript,
                "job_id": job_id,
            },
        )

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error while processing job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc
    finally:
        # Keep the audio/video temp files only as long as needed for processing;
        # the transcript text itself lives in JOB_RESULTS for the download route.
        cleanup_temp_files(work_dir)


@app.get("/download/{job_id}")
async def download(job_id: str):
    transcript = JOB_RESULTS.get(job_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="Transcript not found or already cleaned up.")
    return PlainTextResponse(
        content=transcript,
        media_type="text/plain",
        headers={"Content-Disposition": "attachment; filename=transcript.txt"},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "whisper_loaded": "whisper" in ML_MODELS}

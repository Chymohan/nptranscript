# Nepali Transcriber

FastAPI app that transcribes Nepali speech from a YouTube URL or an uploaded
video/audio file, using a fine-tuned Whisper model (`Dragneel/whisper-small-nepali`).
Optionally also runs OCR (EasyOCR) on sampled video frames to capture on-screen text.

## Run locally

```bash
docker build -t nepali-transcriber .
docker run -p 8000:8000 nepali-transcriber
```

Then open http://localhost:8000

Or without Docker (requires `ffmpeg` installed on your system):

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Deploy to Render

This repo includes `render.yaml`. Push to a Git repo, connect it in the Render
dashboard as a Blueprint, or create a new Web Service manually using the
Dockerfile. **Use at least the Starter plan (2GB RAM)** — Whisper and EasyOCR
both load model weights into memory simultaneously.

## How it works

- `audio_only` mode: downloads/extracts audio → 16kHz mono WAV via ffmpeg →
  transcribes with Whisper.
- `video_plus_audio` mode: same as above, plus samples ~10 evenly-spaced video
  frames and runs EasyOCR on each, deduplicating recognized text lines.
- Transcripts are kept in memory (`JOB_RESULTS` dict) for the `/download` route.
  This is fine for a single-instance deployment; restarting the service or
  scaling to multiple instances will lose pending downloads — switch to a
  database or file store if that matters for your use case.
- Temp media files are deleted after each job; only the transcript text persists.

## Notes on issues fixed from the original plan

- `libsndfile1` is a system library, not a PyPI package — moved from
  `requirements.txt` into the Dockerfile's `apt-get install` step.
- `tesseract-ocr` was listed in the Dockerfile but unused, since the app uses
  EasyOCR (pure Python, no Tesseract binary needed) — removed.

## What's verified vs. not

Everything in this sandbox was tested with the real FastAPI app, real Jinja2
templates, and real routing/error-handling logic, using a `TestClient` against
the live ASGI app. The only things mocked were the actual model downloads
(`transformers`, `easyocr`, `torch`) and the `ffmpeg`/`yt-dlp` binaries, since
this sandbox has no GPU, no multi-GB model downloads, and a network allowlist
that blocks Hugging Face / YouTube. Confirmed working end-to-end here:

- Route registration, index page rendering, static file serving
- Form validation (bad `source_type`/`mode` → 400)
- Full `audio_only` and `video_plus_audio` request flow through to a rendered
  transcript and a working `/download/{job_id}` with correct headers
- 404 handling for unknown job IDs

Needs a real run on your machine or on Render to confirm: actual Whisper
transcription quality/timing on real Nepali audio, actual EasyOCR frame
detection accuracy, real `yt-dlp` extraction against live YouTube URLs, and
that the whole stack fits comfortably in 2GB RAM with both models loaded.

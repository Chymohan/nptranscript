FROM python:3.11-slim

# System dependencies:
# - ffmpeg: audio/video extraction (yt-dlp postprocessing + our extract step)
# - libsndfile1: required by the `soundfile` Python package
# (EasyOCR is pure Python and needs no extra system binary beyond these.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Render (and most PaaS) inject $PORT at runtime; default to 8000 for local/Docker runs.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

FROM python:3.11-slim

# ffmpeg is required for audio/video processing (whisper, edge-tts, video split/merge)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Some deps (openai-whisper, pyannote's setuptools-based build backends) need pkg_resources
# at build time. Installing setuptools here isn't enough on its own because pip normally
# builds each package in an isolated env — so we also disable build isolation below.
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# CPU-only torch build — much smaller than the default CUDA wheel, and Render has no GPU
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt

COPY bot.py .

CMD ["python", "bot.py"]

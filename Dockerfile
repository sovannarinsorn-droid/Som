FROM python:3.11-slim

# ffmpeg required for audio/video processing; build-essential for any C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# setuptools>=81 removed pkg_resources, which openai-whisper's legacy setup.py needs.
# Pin it, and use --no-build-isolation so pip uses THIS setuptools instead of
# silently downloading the latest one into a throwaway build env.
RUN pip install --no-cache-dir --upgrade pip "setuptools<81" wheel

# CPU-only torch — smaller than the CUDA build, and Render has no GPU
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install whisper separately, BEFORE requirements.txt, with build isolation off
RUN pip install --no-cache-dir --no-build-isolation openai-whisper==20231117

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py .

CMD ["python", "bot.py"]

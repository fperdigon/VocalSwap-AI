FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COQUI_TOS_AGREED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The constraints file keeps pip from replacing the CUDA torch build or pulling
# incompatible transformers/numpy releases.
COPY constraints-gpu.txt /app/constraints-gpu.txt
RUN pip install --no-cache-dir -c constraints-gpu.txt \
        coqui-tts==0.28.0 whisperx==3.3.1 demucs==4.1.0 librosa==0.11.0 pydub==0.25.1 \
        faster-whisper==1.1.0 ctranslate2==4.4.0 transformers==4.57.6 typing_extensions==4.16.0 \
        moviepy setuptools soundfile requests "numpy<2"

COPY *.py /app/

# Model caches live under /root/.cache; mount a volume there to avoid re-downloading.
# Work files (videos, outputs) are expected under /data.
WORKDIR /data
ENTRYPOINT ["python", "/app/main.py"]

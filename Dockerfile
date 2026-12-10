# Self-contained Docker image for DSAI 456 Egyptian Arabic Lecture ASR
# Default builds a lean CPU-compatible image (~2.5 GB) that runs on any machine.
# For NVIDIA GPU container support, pass: --build-arg TORCH_INDEX_URL=https://pypi.org/simple
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# System audio libraries (libsndfile + ffmpeg for mp3/m4a/wav decoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "torch==2.15.0" --index-url "${TORCH_INDEX_URL}" && \
    pip install --no-cache-dir -r requirements.txt

# Pre-cache openai/whisper-small inside the image so the reviewer needs zero downloads at runtime
RUN python -c "from transformers import WhisperProcessor, WhisperForConditionalGeneration; \
    WhisperProcessor.from_pretrained('openai/whisper-small'); \
    WhisperForConditionalGeneration.from_pretrained('openai/whisper-small')"

# Copy project source, configs, saved fine-tuned LoRA adapter, evaluation reports, plots, and sample clips
COPY . .

EXPOSE 7860

# Verify unit tests inside the built image
RUN python -m pytest tests/test_project.py -v

# Default command: re-run the (offline, deterministic) test-set evaluation from the
# saved model predictions, then launch the Gradio demo. Evaluation takes seconds
# because it scores precomputed predictions — no training or GPU required.
CMD ["sh", "-c", "python -m src.evaluate && python app.py"]

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first (~180 MB instead of ~2.5 GB CUDA build), then runtime deps
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
    && pip install --no-cache-dir -r requirements-deploy.txt

# Pre-cache Detoxify ("original") checkpoint & bert-base-uncased tokenizer/config as uid 1000
RUN mkdir -p /home/user/.cache/huggingface /home/user/.cache/torch \
    && chown -R user:user /home/user /app
USER user
RUN python -c "from detoxify import Detoxify; Detoxify('original', device='cpu')"

# Copy only runtime backend, inference package, configs, research metadata, and static figures
COPY --chown=user:user DATA_DICTIONARY.md ./
COPY --chown=user:user configs ./configs
COPY --chown=user:user data/splits/split_manifest.json ./data/splits/split_manifest.json
COPY --chown=user:user reports ./reports
COPY --chown=user:user visualizations ./visualizations
COPY --chown=user:user src/wtc/__init__.py src/wtc/config.py src/wtc/preprocess.py src/wtc/inference.py src/wtc/bigru_module.py src/wtc/distilroberta_module.py ./src/wtc/
COPY --chown=user:user models ./models
COPY --chown=user:user backend ./backend

EXPOSE 7860

# Download missing inference weights from HF_MODEL_REPO (if set), then start FastAPI
CMD ["sh", "-c", "python backend/scripts/download_models.py && exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

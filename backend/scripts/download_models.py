"""
backend/scripts/download_models.py
----------------------------------
Ensures the required inference model weight files exist in `models/` before
starting the FastAPI server. If missing and `HF_MODEL_REPO` is configured,
downloads only the minimal inference weights (~382 MB) from Hugging Face Hub.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wtc.download_models")

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"

MODEL_FILE_MAP = {
    "1_tfidf_lr": [
        "1_tfidf_lr/classifiers.joblib",
        "1_tfidf_lr/vectorizer_char.joblib",
        "1_tfidf_lr/vectorizer_word.joblib",
    ],
    "2b_bigru_attn_v2": [
        "2b_bigru_attn_v2/model.pt",
    ],
    "3_distilroberta": [
        "3_distilroberta/model.safetensors",
    ],
}


def get_required_files() -> list[str]:
    raw = os.getenv("ENABLED_MODELS", "").strip()
    if not raw:
        enabled = set(MODEL_FILE_MAP.keys())
    else:
        enabled = {m.strip() for m in raw.split(",") if m.strip()}
    files: list[str] = []
    for m_id, rels in MODEL_FILE_MAP.items():
        if m_id in enabled:
            files.extend(rels)
    return files


def ensure_models_present() -> None:
    """Verify or download required inference weights from Hugging Face Hub."""
    required_files = get_required_files()
    missing = [rel for rel in required_files if not (MODELS_DIR / rel).exists()]
    if not missing:
        logger.info("All %d required model weight files are already present.", len(required_files))
        return

    repo_id = os.getenv("HF_MODEL_REPO", "").strip()
    if not repo_id:
        logger.warning(
            "Missing model weight files (%s) and HF_MODEL_REPO is not set. "
            "Models with missing weights will be marked unavailable.",
            missing,
        )
        return

    token = os.getenv("HF_TOKEN") or None
    from huggingface_hub import hf_hub_download

    logger.info("Downloading %d missing model files from Hugging Face repo '%s'...", len(missing), repo_id)
    for rel in missing:
        dest_dir = (MODELS_DIR / rel).parent
        dest_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching %s ...", rel)
        hf_hub_download(
            repo_id=repo_id,
            filename=rel,
            local_dir=str(MODELS_DIR),
            token=token,
        )
    logger.info("Model download complete.")


if __name__ == "__main__":
    ensure_models_present()

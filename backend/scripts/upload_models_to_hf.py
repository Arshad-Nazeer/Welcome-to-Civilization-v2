"""
backend/scripts/upload_models_to_hf.py
--------------------------------------
Uploads ONLY the 5 required inference weight files (~382 MB total, instead of
~1.87 GB of training checkpoints) to a Hugging Face Model repository.

Usage:
    .venv\\Scripts\\python.exe backend/scripts/upload_models_to_hf.py --repo-id <hf-username>/wtc-models
"""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"

INFERENCE_FILES = [
    "1_tfidf_lr/classifiers.joblib",
    "1_tfidf_lr/vectorizer_char.joblib",
    "1_tfidf_lr/vectorizer_word.joblib",
    "2b_bigru_attn_v2/model.pt",
    "3_distilroberta/model.safetensors",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload inference weights to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. Arshad-Nazeer/wtc-models")
    parser.add_argument("--private", action="store_true", help="Create the model repository as private")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    for rel in INFERENCE_FILES:
        local_path = MODELS_DIR / rel
        if not local_path.exists():
            raise FileNotFoundError(f"Required inference file missing: {local_path}")
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"Uploading {rel} ({size_mb:.2f} MB) -> {args.repo_id}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=rel,
            repo_id=args.repo_id,
            repo_type="model",
        )
    print(f"Done! Set HF_MODEL_REPO={args.repo_id} on your Hugging Face Space.")


if __name__ == "__main__":
    main()

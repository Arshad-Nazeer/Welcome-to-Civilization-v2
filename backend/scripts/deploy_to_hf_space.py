"""
backend/scripts/deploy_to_hf_space.py
-------------------------------------
Packages ONLY the minimal runtime backend files (~15 MB, excluding heavy model
binaries and training/frontend files) and deploys to a free Hugging Face Docker Space.
Also configures Space variables and MONGODB_URI secret from backend/.env.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]


def stage_space_files(stage_dir: Path) -> None:
    """Copy only required runtime files into stage_dir."""
    # 1. Root files
    for fname in ["Dockerfile", "requirements-deploy.txt", "DATA_DICTIONARY.md", ".dockerignore"]:
        shutil.copy2(REPO_ROOT / fname, stage_dir / fname)

    # Space README.md with YAML metadata
    shutil.copy2(REPO_ROOT / "deploy" / "hf_space" / "README.md", stage_dir / "README.md")

    # 2. Configs & split manifest
    shutil.copytree(REPO_ROOT / "configs", stage_dir / "configs")
    (stage_dir / "data" / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "data" / "splits" / "split_manifest.json",
        stage_dir / "data" / "splits" / "split_manifest.json",
    )

    # 3. Reports & visualizations (exclude smoke visualizations)
    shutil.copytree(REPO_ROOT / "reports", stage_dir / "reports")
    shutil.copytree(
        REPO_ROOT / "visualizations",
        stage_dir / "visualizations",
        ignore=shutil.ignore_patterns("3_distilroberta_smoke"),
    )

    # 4. Runtime src/wtc modules only
    wtc_dest = stage_dir / "src" / "wtc"
    wtc_dest.mkdir(parents=True, exist_ok=True)
    for mod in [
        "__init__.py",
        "config.py",
        "preprocess.py",
        "inference.py",
        "bigru_module.py",
        "distilroberta_module.py",
    ]:
        shutil.copy2(REPO_ROOT / "src" / "wtc" / mod, wtc_dest / mod)

    # 5. Model metadata/tokenizer files ONLY (weights are downloaded from HF_MODEL_REPO)
    model_dirs = ["1_tfidf_lr", "2_bigru_attn", "2b_bigru_attn_v2", "3_distilroberta", "detoxify"]
    for m_dir in model_dirs:
        src_m = REPO_ROOT / "models" / m_dir
        dst_m = stage_dir / "models" / m_dir
        dst_m.mkdir(parents=True, exist_ok=True)
        for f in src_m.iterdir():
            if f.is_file() and f.suffix in {".json", ".txt"}:
                shutil.copy2(f, dst_m / f.name)

    # 6. Backend directory (exclude .env, __pycache__, tests)
    shutil.copytree(
        REPO_ROOT / "backend",
        stage_dir / "backend",
        ignore=shutil.ignore_patterns(".env", "__pycache__", "*.pyc", "tests", ".pytest_cache"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy lean backend to Hugging Face Docker Space")
    parser.add_argument("--space-id", required=True, help="Target HF Space ID, e.g. Arshadxpotato/wtc-moderation-api")
    parser.add_argument("--model-repo", required=True, help="HF Model repo ID, e.g. Arshadxpotato/wtc-models")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)

    print(f"Creating/verifying Docker Space: {args.space_id}...")
    api.create_repo(
        repo_id=args.space_id,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )

    # Read MONGODB_URI from local backend/.env without logging the value
    env_vals = dotenv_values(REPO_ROOT / "backend" / ".env")
    mongo_uri = env_vals.get("MONGODB_URI") or env_vals.get("MONGO_URI")
    if mongo_uri and "mongodb" in mongo_uri:
        api.add_space_secret(repo_id=args.space_id, key="MONGODB_URI", value=mongo_uri)
        print("Configured Space secret: MONGODB_URI")
    else:
        print("Warning: Valid MONGODB_URI not found in backend/.env; configure it manually in Space Settings.")

    api.add_space_variable(repo_id=args.space_id, key="MONGODB_DB_NAME", value="wtc")
    api.add_space_variable(repo_id=args.space_id, key="HF_MODEL_REPO", value=args.model_repo)
    api.add_space_variable(repo_id=args.space_id, key="ENVIRONMENT", value="production")
    print("Configured Space variables: MONGODB_DB_NAME, HF_MODEL_REPO, ENVIRONMENT")

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "space"
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_space_files(stage_dir)

        total_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"Staged Space payload size: {total_mb:.2f} MB. Uploading to {args.space_id}...")

        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.space_id,
            repo_type="space",
            commit_message="Deploy lean Welcome to Civilization moderation backend",
            delete_patterns="*",
        )

    owner, space_name = args.space_id.split("/", 1)
    direct_url = f"https://{owner.lower()}-{space_name.lower()}.hf.space"
    print(f"Space uploaded: https://huggingface.co/spaces/{args.space_id}")
    print(f"Expected Space API URL: {direct_url}")


if __name__ == "__main__":
    main()

---
title: Welcome to Civilization API
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Welcome to Civilization — Moderation API

FastAPI multi-model toxicity moderation backend serving:
- `1_tfidf_lr` (Word/Char TF-IDF + Logistic Regression)
- `2b_bigru_attn_v2` (BiGRU + Attention)
- `3_distilroberta` (Fine-tuned DistilRoBERTa)
- `detoxify` (External pretrained baseline)

## Required Space Secrets & Variables
- Secret: `MONGODB_URI` — MongoDB Atlas connection string
- Variable: `MONGODB_DB_NAME` = `wtc`
- Variable: `HF_MODEL_REPO` = `<your-hf-username>/wtc-models`
- Variable: `ENVIRONMENT` = `production`
- Variable: `CORS_ORIGINS` = `["https://<your-vercel-app>.vercel.app"]`

# Deployment Guide

Deploy the Fake News Detection Streamlit app to cloud platforms.

---

## Prerequisites

- Git repository with project code
- `requirements.txt` at repo root
- For full ML features: pre-train model locally and commit `models/fake_news_model.pkl` **or** train on first run (slow on free tier)
- Kaggle dataset: host CSVs externally or use sample data script for demos

---

## 1. Streamlit Cloud

1. Push project to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. **New app** → select repo and branch
4. **Main file path:** `app/streamlit_app.py`
5. Add secrets if needed (none required for basic app)
6. Deploy

**Notes:**

- Free tier has memory limits; use smaller `--sample-size` for training in-app
- Include `packages.txt` only if system libraries are required
- `.streamlit/config.toml` applies theme automatically

---

## 2. Hugging Face Spaces

1. Create account at [huggingface.co](https://huggingface.co)
2. **New Space** → SDK: **Streamlit**
3. Upload files or connect Git repo
4. Add `README.md` in Space with:

```yaml
---
title: Fake News Detection
emoji: 📰
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.28.0
app_file: app/streamlit_app.py
pinned: false
---
```

5. Ensure `requirements.txt` is at Space root
6. Push code; Space builds automatically

**For ML model:** Commit a trained `.pkl` under `models/` or document that users must train first.

---

## 3. Render

1. Create account at [render.com](https://render.com)
2. **New Web Service** → connect GitHub repo
3. Settings:
   - **Environment:** Python 3
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `streamlit run app/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0`
4. Use `Procfile` already included in project
5. Set `runtime.txt` to `python-3.11.9`
6. Deploy

**Free tier:** May sleep after inactivity; cold starts are slow.

---

## 4. Railway

1. Create project at [railway.app](https://railway.app)
2. **Deploy from GitHub**
3. Add **Nixpacks** or Dockerfile (optional)
4. Set start command:

```bash
streamlit run app/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
```

5. Set environment variable `PORT` if required by platform
6. Deploy

---

## Files included in this project

| File | Purpose |
|------|---------|
| `Procfile` | Render/Heroku-style process |
| `runtime.txt` | Python version pin |
| `.streamlit/config.toml` | Theme and server settings |
| `packages.txt` | OS-level deps for Streamlit Cloud |

---

## Production tips

1. **Pre-train locally** and upload `models/fake_news_model.pkl` to avoid training on every deploy
2. **Do not commit** large CSV files; use Git LFS or external storage
3. Pin versions in `requirements.txt` for reproducible builds
4. Set `headless = true` in Streamlit config for cloud
5. Monitor memory when using transformers (BERT)

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Module not found | Check `requirements.txt` and rebuild |
| NLTK errors | Add download step in build or bundle data |
| Out of memory | Reduce sample size; skip BERT on free tier |
| Port binding | Use `$PORT` and `0.0.0.0` address |

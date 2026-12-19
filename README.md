# Indic Smishing Guard

An Adversarially Robust and Explainable Hybrid Framework for Smishing Detection with Cross-Dataset Evaluation.

## Scope & Guardrails
- **Supported scripts/dialects:** English/Latin, Devanagari, Kannada, Tamil, Telugu, Malayalam, Gujarati, Gurmukhi, plus code-mixed Hinglish, Kanglish, Tanglish, Tenglish, and Manglish.
- **Excluded:** Bangla (`\u0980-\u09FF`) is completely excluded from datasets and runtime classification.
- **Free-tier deployment:** FastAPI + Uvicorn (Render Free, 512 MB RAM, `--workers 1`) and Next.js + Tailwind (Vercel Hobby Free).

## Quick Start (Windows PowerShell)
```powershell
# 1. Data preparation
python scripts\bootstrap_indic_data.py
python scripts\prepare_datasets.py

# 2. Train & evaluate
python -m src.models.train_fusion --max-rows 60000 --svd-components 128 --max-iter 25
python -m src.evaluation.robustness_eval
python -m src.evaluation.lodo_eval --max-rows 30000 --svd-components 64

# 3. Tests & API server
python -m pytest -q
uvicorn app.main:app --reload --port 8000

# 4. Next.js UI (in a second terminal)
cd ui
npm install
npm run dev
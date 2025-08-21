# CredTech Hackathon — Round 1 Prototype (Explainable Credit Scorecard)

A minimal, working Round-1 build for the **Explainable Credit Intelligence Platform**.

## ✨ What this does (Round 1 scope)
- Ingests **structured** features (Revenue, Debt, Equity) and **unstructured** sentiment (VADER over demo headlines).
- Trains a **GradientBoostingRegressor** to output a 0–100 **credit score**.
- Provides **SHAP-based explainability** of the score.
- Serves an **interactive Streamlit dashboard**.

> Round 2: Replace demo headlines with real News API, attach Yahoo Finance/FRED for live data, add scheduling.

## 🗂️ Project Layout
```
credtech-hackathon/
├─ data/
│  ├─ sample_train.csv
│  └─ sample_companies.csv
├─ src/
│  ├─ ingest.py          # Structured + unstructured (offline-safe) features
│  ├─ preprocess.py      # Feature matrix builder
│  ├─ model.py           # Train / load model
│  └─ explain.py         # SHAP explainability
├─ dashboard/
│  └─ app.py             # Streamlit UI
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

## 🚀 Quickstart (Local)
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python -c "from src.model import train_model; print(train_model())"  # trains and saves model.pkl
streamlit run dashboard/app.py
```

Visit `http://localhost:8501`, try tickers like `AAPL`, `MSFT`, `NVDA`.

## 🧠 Model + Explainability
- **Model:** GradientBoostingRegressor (fast, strong baseline).
- **Explainability:** SHAP contributions per feature (bar chart + plain-language summary).

## 🔌 Where to plug real data (for Round 2)
- `src/ingest.py#get_structured_features`: add Yahoo Finance/FRED calls.
- `src/ingest.py#get_unstructured_news_sentiment`: replace demo headlines with NewsAPI/Google News search.
- Add Airflow/GitHub Actions for periodic refresh + retraining.

## 🧪 Notes
- Sample data is synthetic for demonstration; replace with real financials before final scoring.
- No LLM used for explainability (as per rules).

---

**Made for IIT Kanpur CredTech Hackathon — Round 1**

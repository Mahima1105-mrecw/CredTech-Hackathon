import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.model import load_model
from src.ingest import get_company_features_with_sentiment
from src.explain import shap_explain

st.set_page_config(page_title="Explainable Credit Intelligence", layout="wide")
st.title("📊 Explainable Credit Intelligence Platform — Round 1 Prototype")

st.caption("Enter a company ticker from the sample set: AAPL, MSFT, GOOGL, AMZN, TSLA, JPM, NFLX, META, NVDA, IBM")

ticker = st.text_input("Company Ticker", "AAPL").upper()
run = st.button("Compute Credit Score")

# Load model
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model.pkl")
model = load_model(model_path)

if run:
    # Get features (with offline-safe sentiment)
    feats = get_company_features_with_sentiment(ticker)
    X = pd.DataFrame([feats])

    # Predict score
    score = float(model.predict(X)[0])
    col1, col2 = st.columns([1,2])
    with col1:
        st.metric("Credit Score (0-100)", f"{score:.2f}")
        if score >= 80:
            st.success("Low Risk")
        elif score >= 50:
            st.warning("Watchlist")
        else:
            st.error("High Risk")

    # SHAP explainability
    contrib = shap_explain(model, X)
    with col2:
        st.subheader("Feature Contributions (SHAP)")
        fig, ax = plt.subplots()
        ax.barh(contrib["feature"], contrib["contribution"])
        ax.set_xlabel("Contribution to Prediction")
        st.pyplot(fig)

    # Plain-language explanation
    st.subheader("Plain-language Summary")
    top_neg = contrib.sort_values("contribution").head(1).iloc[0]
    top_pos = contrib.sort_values("contribution", ascending=False).head(1).iloc[0]
    summary = f"Score influenced most negatively by **{top_neg['feature']}** and positively by **{top_pos['feature']}**. "
    summary += "News sentiment is incorporated via VADER over recent headlines (demo set in Round 1)."
    st.markdown(summary)

    # Simple score trend (demo: generate last 7 days around this score)
    st.subheader("Score Trend (Last 7 days — demo)")
    import numpy as np
    last7 = [score + np.random.normal(0, 1.2) for _ in range(7)]
    dates = pd.date_range(end=pd.Timestamp.today(), periods=7)
    trend_df = pd.DataFrame({"date": dates, "score": last7})
    st.line_chart(trend_df.set_index("date"))

st.divider()
st.markdown("""
**Notes (Round 1):**
- Data sources: structured (revenue, debt, equity from sample dataset), unstructured (news sentiment via VADER on demo headlines).
- Model: GradientBoostingRegressor. Explainability: SHAP.
- For Round 2, plug real APIs (Yahoo Finance, FRED, News) and schedule periodic refresh.
""")

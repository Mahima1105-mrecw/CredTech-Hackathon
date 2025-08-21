import os
import json
import time
from typing import Tuple, Dict, Any, List
import pandas as pd

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# NOTE: Internet calls (APIs) are optional. This module supports offline fallback
# using sample data in data/sample_train.csv.

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
SAMPLE_TRAIN = os.path.join(DATA_DIR, "sample_train.csv")
SAMPLE_COMPANIES = os.path.join(DATA_DIR, "sample_companies.csv")

def _fallback_company_features(ticker: str) -> Dict[str, Any]:
    df = pd.read_csv(SAMPLE_TRAIN)
    row = df[df["Ticker"] == ticker].head(1)
    if row.empty:
        # Unknown ticker -> average of dataset as fallback
        return {
            "Revenue": float(df["Revenue"].mean()),
            "Debt": float(df["Debt"].mean()),
            "Equity": float(df["Equity"].mean()),
            "Sentiment": float(df["Sentiment"].mean()),
        }
    r = row.iloc[0]
    return {
        "Revenue": float(r["Revenue"]),
        "Debt": float(r["Debt"]),
        "Equity": float(r["Equity"]),
        "Sentiment": float(r["Sentiment"]),
    }

def get_structured_features(ticker: str) -> Dict[str, Any]:
    """Return structured features for a ticker.
    In Round 1, we keep it simple and rely on offline fallback.
    You can plug Yahoo Finance here when running locally.
    """
    return _fallback_company_features(ticker)

def get_unstructured_news_sentiment(query: str, headlines: List[str] = None) -> float:
    """Compute sentiment from a list of headlines.
    If no headlines are provided (e.g. API key missing), we use a small
    static set for demo so that explainability still works.
    """
    if headlines is None or len(headlines) == 0:
        # Demo headlines (replace with API results when online)
        headlines = [
            f"{query} beats earnings expectations and guides higher",
            f"{query} faces supply chain concerns amid global slowdown",
            f"Analysts raise outlook on {query} after product launch",
        ]
        headlines = [h.format(query=query) for h in headlines]

    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(h)["compound"] for h in headlines]
    if len(scores) == 0:
        return 0.0
    return float(sum(scores)/len(scores))

def get_company_features_with_sentiment(ticker: str) -> Dict[str, Any]:
    feats = get_structured_features(ticker)
    # If you have a News API key, fetch headlines here; else the function will use demo headlines.
    sentiment = get_unstructured_news_sentiment(query=ticker)
    feats["Sentiment"] = sentiment
    return feats

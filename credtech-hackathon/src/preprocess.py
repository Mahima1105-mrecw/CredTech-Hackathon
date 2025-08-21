import pandas as pd

def build_feature_matrix(df: pd.DataFrame):
    X = df[["Revenue","Debt","Equity","Sentiment"]].copy()
    y = df["CreditScore"].copy() if "CreditScore" in df.columns else None
    X = X.fillna(0)
    return X, y

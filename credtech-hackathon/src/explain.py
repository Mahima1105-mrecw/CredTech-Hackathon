import shap
import pandas as pd

def shap_explain(model, X: pd.DataFrame) -> pd.DataFrame:
    """Return SHAP contribution table for the first row in X."""
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    # Take first instance
    vals = shap_values.values[0]
    cols = list(X.columns)
    df = pd.DataFrame({ "feature": cols, "contribution": vals }).sort_values("contribution", ascending=True)
    return df

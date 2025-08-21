import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

from .preprocess import build_feature_matrix

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(ROOT, "data")
MODEL_PATH = os.path.join(ROOT, "model.pkl")

def train_model(csv_path: str = os.path.join(DATA, "sample_train.csv"), save_path: str = MODEL_PATH):
    df = pd.read_csv(csv_path)
    X, y = build_feature_matrix(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    model = GradientBoostingRegressor(random_state=42)
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    mse = mean_squared_error(yte, preds)
    joblib.dump(model, save_path)
    return float(mse), save_path

def load_model(path: str = MODEL_PATH):
    return joblib.load(path)

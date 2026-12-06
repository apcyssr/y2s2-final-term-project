from pathlib import Path
import joblib
import pandas as pd
from .train_movielens import build_features, GENRES

BASE = Path(__file__).parent
_bundle = joblib.load(BASE / "movielens_model.pkl")

def predict_like(gender, age, occupation, genres, year):
    df = pd.DataFrame([{
        "gender": gender, "age": age, "occupation": occupation,
        "title": f"Movie ({year})", "genres": "|".join(genres)}])
    X = build_features(df)[_bundle["columns"]]
    prob = float(_bundle["model"].predict_proba(X)[0][1])
    return {"liked": prob >= 0.5, "probability": round(prob, 4)}

def load_movielens_metrics():
    return {
        "model_name": _bundle["name"],
        "cv_comparison": pd.read_csv(BASE / "movielens_metrics.csv").to_dict("records"),
        "test_result": pd.read_csv(BASE / "movielens_test_metrics.csv").to_dict("records"),
    }
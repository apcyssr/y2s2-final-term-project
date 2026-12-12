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
    raw = {"gender": gender, "age": age, "occupation": occupation,
           "genres": ", ".join(genres), "year": year}
    return {"liked": prob >= 0.5, "probability": round(prob, 4), "shap": explain(X, raw)}


def _group(col: str) -> str:
    """원-핫 열 → 원래 변수 / คอลัมน์ one-hot → ตัวแปรเดิม"""
    if col == "gender_F":
        return "gender"
    if col.startswith("occ_"):
        return "occupation"
    if col.startswith("genre_"):
        return "genres"
    return col                                          # age, year


def explain(X, raw: dict):
    """SHAP 값 (XGBoost TreeSHAP, log-odds) — Pipeline의 스케일러를 먼저 적용
    ค่า SHAP (TreeSHAP ของ XGBoost) — ต้องผ่าน scaler ใน Pipeline ก่อน
    + 값 → 좋아함 쪽 / ค่าบวกดันไปทาง 'ชอบ'"""
    try:
        import xgboost as xgb
        pipe = _bundle["model"]
        Xs = pipe[:-1].transform(X)
        contrib = pipe[-1].get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[0]
    except Exception:
        return None
    total = {}
    for name, v in zip(_bundle["columns"], contrib[:-1]):
        key = _group(name)
        total[key] = total.get(key, 0.0) + float(v)
    items = [{"feature": k, "value": str(raw[k]), "shap": round(v, 4)} for k, v in total.items()]
    items.sort(key=lambda d: -abs(d["shap"]))
    return {"base": round(float(contrib[-1]), 4), "items": items}

def load_movielens_metrics():
    return {
        "model_name": _bundle["name"],
        "cv_comparison": pd.read_csv(BASE / "movielens_metrics.csv").to_dict("records"),
        "test_result": pd.read_csv(BASE / "movielens_test_metrics.csv").to_dict("records"),
    }
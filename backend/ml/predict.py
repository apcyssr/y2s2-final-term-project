from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).parent
model = joblib.load(BASE / "best_xgb_model.pkl")
scaler = joblib.load(BASE / "scaler.pkl")

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
            "Embarked_Q", "Embarked_S",
            "Title_Miss", "Title_Mr", "Title_Mrs", "Title_Rare"]
NUM_COLS = ["Age", "Fare", "SibSp", "Parch"]

def _row(pclass, sex, age, sibsp, parch, fare, embarked, title):
    row = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": 1 if sex == "female" else 0,
        "Age": age, "SibSp": sibsp, "Parch": parch, "Fare": fare,
        "Embarked_Q": int(embarked == "Q"),
        "Embarked_S": int(embarked == "S"),
        "Title_Miss": int(title == "Miss"),
        "Title_Mr": int(title == "Mr"),
        "Title_Mrs": int(title == "Mrs"),
        "Title_Rare": int(title == "Rare"),
    }])[FEATURES]
    row[NUM_COLS] = scaler.transform(row[NUM_COLS])   # สำคัญ / 중요
    return row


def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked, title):
    row = _row(pclass, sex, age, sibsp, parch, fare, embarked, title)
    prob = float(model.predict_proba(row)[0][1])
    return {"survived": prob >= 0.5, "probability": round(prob, 4),
            "shap": explain(row, dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch,
                                      fare=fare, embarked=embarked, title=title))}


GROUPS = {"Pclass": "pclass", "Sex": "sex", "Age": "age", "SibSp": "sibsp", "Parch": "parch",
          "Fare": "fare", "Embarked_Q": "embarked", "Embarked_S": "embarked",
          "Title_Miss": "title", "Title_Mr": "title", "Title_Mrs": "title", "Title_Rare": "title"}


def explain(row, raw: dict):
    """SHAP 값 (XGBoost 내장 TreeSHAP, 단위: log-odds) — 원-핫 열은 원래 변수로 합침
    ค่า SHAP (TreeSHAP ในตัว XGBoost หน่วย log-odds) — รวมคอลัมน์ one-hot กลับเป็นตัวแปรเดิม
    + 값 → 생존 쪽으로, − 값 → 사망 쪽으로 / ค่าบวกดันไปทางรอด ค่าลบดันไปทางไม่รอด"""
    try:
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0]
    except Exception:
        return None
    total = {}
    for name, v in zip(FEATURES, contrib[:-1]):
        key = GROUPS[name]
        total[key] = total.get(key, 0.0) + float(v)
    items = [{"feature": k, "value": str(raw[k]), "shap": round(v, 4)} for k, v in total.items()]
    items.sort(key=lambda d: -abs(d["shap"]))
    return {"base": round(float(contrib[-1]), 4), "items": items}

def load_metrics():
    comp = pd.read_csv(BASE / "metrics.csv").to_dict("records")
    test = pd.read_csv(BASE / "test_metrics.csv").to_dict("records")
    return {"cv_comparison": comp, "test_result": test}
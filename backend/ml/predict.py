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

def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked, title):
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
    prob = float(model.predict_proba(row)[0][1])
    return {"survived": prob >= 0.5, "probability": round(prob, 4)}

def load_metrics():
    comp = pd.read_csv(BASE / "metrics.csv").to_dict("records")
    test = pd.read_csv(BASE / "test_metrics.csv").to_dict("records")
    return {"cv_comparison": comp, "test_result": test}
# -*- coding: utf-8 -*-
"""Titanic 생존 예측 학습 스크립트 (backend/ml/train.py)

실행: 프로젝트 루트(term-project)에서  python backend/ml/train.py
산출물(backend/ml/): best_xgb_model.pkl, scaler.pkl, metrics.csv, test_metrics.csv
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, recall_score, precision_score,
    f1_score, average_precision_score, roc_auc_score,
)

warnings.filterwarnings("ignore")

# 이 파일이 있는 폴더(backend/ml)를 기준으로 경로 지정 → 어디서 실행해도 안전
BASE = Path(__file__).parent
MODEL_PATH = BASE / "best_xgb_model.pkl"
SCALER_PATH = BASE / "scaler.pkl"

URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/"

TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
            "Embarked_Q", "Embarked_S",
            "Title_Miss", "Title_Mr", "Title_Mrs", "Title_Rare"]
NUM_COLS = ["Age", "Fare", "SibSp", "Parch"]


# ---------------------------------------------------------------
# 1. 전처리 (train / test 공통)
# ---------------------------------------------------------------
def preprocess(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df = df.drop(columns=["PassengerId", "Ticket", "Cabin"], errors="ignore")

    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    df["Title"] = df["Title"].map(TITLE_MAP).fillna("Rare")
    df = df.drop(columns=["Name"])

    df["Embarked"] = df["Embarked"].fillna("S")
    df["Age"] = df["Age"].fillna(df.groupby(["Pclass", "Title"])["Age"].transform("median"))
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=True)

    for col in FEATURES:          # 없는 더미 컬럼은 0으로
        if col not in df.columns:
            df[col] = 0
    return df


def cv_metrics(model, X, y, skf, name):
    """5-Fold CV 평균 지표"""
    rows = {k: [] for k in ["err", "fpr", "rec", "prec", "f1", "pr", "auc"]}
    for tr, te in skf.split(X, y):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        prob = model.predict_proba(X.iloc[te])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y.iloc[te], pred).ravel()
        rows["err"].append(fn + fp)
        rows["fpr"].append(fp / (fp + tn) if (fp + tn) > 0 else 0)
        rows["rec"].append(recall_score(y.iloc[te], pred, zero_division=0))
        rows["prec"].append(precision_score(y.iloc[te], pred, zero_division=0))
        rows["f1"].append(f1_score(y.iloc[te], pred, zero_division=0))
        rows["pr"].append(average_precision_score(y.iloc[te], prob))
        rows["auc"].append(roc_auc_score(y.iloc[te], prob))
    return {
        "Model": name,
        "FN+FP (오분류 수)": np.mean(rows["err"]),
        "FPR (오탐률)": np.mean(rows["fpr"]),
        "Recall (재현율)": np.mean(rows["rec"]),
        "Precision (정밀도)": np.mean(rows["prec"]),
        "F1-Score": np.mean(rows["f1"]),
        "PR_AUC": np.mean(rows["pr"]),
        "AUROC": np.mean(rows["auc"]),
    }


def main():
    # -----------------------------------------------------------
    # 2. 학습 데이터 준비 + 스케일링 (scaler 저장)
    # -----------------------------------------------------------
    train = pd.read_csv(URL + "train.csv")
    d = preprocess(train)
    X = d[FEATURES].copy()
    y = d["Survived"]

    scaler = StandardScaler()
    X[NUM_COLS] = scaler.fit_transform(X[NUM_COLS])
    joblib.dump(scaler, SCALER_PATH)

    # -----------------------------------------------------------
    # 3. 6개 모델 비교 (5-Fold CV)
    # -----------------------------------------------------------
    models = {
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results_df = pd.DataFrame(
        [cv_metrics(m, X, y, skf, n) for n, m in tqdm(models.items())]
    ).round(4)
    print(results_df.to_string(index=False))

    # -----------------------------------------------------------
    # 4. XGBoost 하이퍼파라미터 튜닝
    # -----------------------------------------------------------
    param_distributions = {
        "n_estimators": [50, 100, 150, 200, 300],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 5, 7],
        "gamma": [0, 0.1, 0.2, 0.3, 0.5],
    }
    search = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss"),
        param_distributions, n_iter=50, scoring="f1",
        cv=skf, verbose=1, random_state=42, n_jobs=1,
    )
    search.fit(X, y)
    print("최적 하이퍼파라미터:", search.best_params_)
    print(f"최고 CV F1-Score: {search.best_score_:.4f}")

    best_xgb = search.best_estimator_
    tuned = pd.DataFrame([cv_metrics(best_xgb, X, y, skf, "XGBoost (Tuned)")]).round(4)
    print(tuned.to_string(index=False))

    best_xgb.fit(X, y)                      # 전체 train으로 최종 학습
    joblib.dump(best_xgb, MODEL_PATH)
    print("최적 모델 저장 완료!")

    # -----------------------------------------------------------
    # 5. test.csv + gendermodel.csv 로 최종 평가
    # -----------------------------------------------------------
    test = pd.read_csv(URL + "test.csv").merge(
        pd.read_csv(URL + "gendermodel.csv"), on="PassengerId")
    t = preprocess(test)
    X_test = t[FEATURES].copy()
    y_test = t["Survived"]
    X_test[NUM_COLS] = joblib.load(SCALER_PATH).transform(X_test[NUM_COLS])

    model = joblib.load(MODEL_PATH)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    results_tf = pd.DataFrame([{
        "Model": "XGBoost (Tuned)",
        "Accuracy (정확도)": round(accuracy_score(y_test, pred), 4),
        "FN+FP (오분류 수)": int(fn + fp),
        "FPR (오탐률)": round(fp / (fp + tn), 4),
        "Recall (재현율)": round(recall_score(y_test, pred), 4),
        "Precision (정밀도)": round(precision_score(y_test, pred), 4),
        "F1-Score": round(f1_score(y_test, pred), 4),
        "PR_AUC": round(average_precision_score(y_test, prob), 4),
        "AUROC": round(roc_auc_score(y_test, prob), 4),
    }])
    print("[test + gendermodel.csv 성능]")
    print(results_tf.to_string(index=False))

    # -----------------------------------------------------------
    # 6. API가 읽을 결과 표 저장
    # -----------------------------------------------------------
    pd.concat([results_df, tuned]).to_csv(BASE / "metrics.csv", index=False)
    results_tf.to_csv(BASE / "test_metrics.csv", index=False)
    print("metrics.csv, test_metrics.csv 저장 완료!")


if __name__ == "__main__":
    main()

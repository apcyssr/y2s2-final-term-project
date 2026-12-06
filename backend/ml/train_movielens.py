from pathlib import Path
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, average_precision_score)

BASE = Path(__file__).parent
D = BASE / "data" / "movielens"
N_SAMPLE = 30000          # 100만 행은 KNN이 너무 느려서 샘플링 / สุ่มมาใช้
GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
          "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """gender, age, occupation, genres, year → 숫자 피처 (예측 때도 같은 컬럼)"""
    cols = {}
    cols["gender_F"] = (df["gender"] == "F").astype(int)
    cols["age"] = df["age"]
    year = df["title"].str.extract(r"\((\d{4})\)\s*$", expand=False).astype(float)
    cols["year"] = year.fillna(1990)
    for o in range(21):
        cols[f"occ_{o}"] = (df["occupation"] == o).astype(int)
    gl = df["genres"].str.split("|")
    for g in GENRES:
        cols[f"genre_{g}"] = gl.map(lambda s: int(g in s))
    return pd.DataFrame(cols)


def main():
    users = pd.read_table(D / "users.dat", sep="::", header=None, engine="python",
                          names=["user_id", "gender", "age", "occupation", "zip"])
    ratings = pd.read_table(D / "ratings.dat", sep="::", header=None, engine="python",
                            names=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.read_table(D / "movies.dat", sep="::", header=None, engine="python",
                           names=["movie_id", "title", "genres"], encoding="utf-8")
    data = ratings.merge(users, on="user_id").merge(movies, on="movie_id")
    data = data.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

    y = (data["rating"] >= 4).astype(int)          # 1 = 좋아함 / ชอบ
    X = build_features(data)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    p = y.mean()
    print(f"기준선(전부 '좋아함'이라 예측) F1 = {2*p/(1+p):.4f}")

    # Pipeline: 스케일러가 모델과 한 몸 → Titanic에서 겪은 scaling 불일치 방지
    models = {
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(max_depth=10, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    }
    scoring = {"recall": "recall", "f1": "f1",
               "auroc": "roc_auc", "pr_auc": "average_precision"}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for name, m in models.items():
        print("평가 중:", name)
        r = cross_validate(make_pipeline(StandardScaler(), m),
                           X_tr, y_tr, cv=skf, scoring=scoring)
        rows.append({"Model": name,
                     "Recall (재현율)": r["test_recall"].mean(),
                     "F1-Score": r["test_f1"].mean(),
                     "AUROC": r["test_auroc"].mean(),
                     "PR_AUC": r["test_pr_auc"].mean()})
    cv_df = pd.DataFrame(rows).round(4)
    print(cv_df.to_string(index=False))

    # AUROC 기준 선정 (F1은 '전부 좋아함'만 해도 높게 나와 왜곡되기 쉬움)
    best_name = cv_df.sort_values("AUROC", ascending=False).iloc[0]["Model"]
    print("선정 모델:", best_name)
    best = make_pipeline(StandardScaler(), models[best_name])
    best.fit(X_tr, y_tr)

    pred = best.predict(X_te)
    prob = best.predict_proba(X_te)[:, 1]
    test_df = pd.DataFrame([{
        "Model": best_name,
        "Accuracy (정확도)": round(accuracy_score(y_te, pred), 4),
        "Recall (재현율)": round(recall_score(y_te, pred), 4),
        "Precision (정밀도)": round(precision_score(y_te, pred), 4),
        "F1-Score": round(f1_score(y_te, pred), 4),
        "AUROC": round(roc_auc_score(y_te, prob), 4),
        "PR_AUC": round(average_precision_score(y_te, prob), 4),
    }])
    print(test_df.to_string(index=False))

    joblib.dump({"model": best, "columns": list(X.columns), "name": best_name},
                BASE / "movielens_model.pkl")
    cv_df.to_csv(BASE / "movielens_metrics.csv", index=False)
    test_df.to_csv(BASE / "movielens_test_metrics.csv", index=False)
    print("저장 완료!")


if __name__ == "__main__":
    main()
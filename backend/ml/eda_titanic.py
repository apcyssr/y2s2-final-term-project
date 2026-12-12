"""Titanic EDA — 그림을 backend/ml/figures/ 에 저장 / บันทึกกราฟไว้ที่ backend/ml/figures/

실행: python backend/ml/eda_titanic.py  (train.py와 같은 데이터 / ข้อมูลชุดเดียวกับ train.py)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # หน้าต่างไม่เด้ง / 창 없이 저장
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/train.csv"

df = pd.read_csv(URL)

# 1) ภาพรวม / 개요
print("rows:", len(df))
print("missing:\n", df.isnull().sum())
print("survival ratio:", round(df.Survived.mean(), 4))

# 2) จำนวนคนรอด / 생존자 수
df["Survived"].map({0: "not survived", 1: "survived"}).value_counts().plot(kind="bar", title="Survived count")
plt.tight_layout(); plt.savefig(FIG / "ti_survived_count.png"); plt.clf()

# 3) อัตรารอดตามเพศ / 성별 생존율
print(df.groupby("Sex")["Survived"].mean().round(4))
df.groupby("Sex")["Survived"].mean().plot(kind="bar", title="Survival rate by sex")
plt.tight_layout(); plt.savefig(FIG / "ti_survival_by_sex.png"); plt.clf()

# 4) อัตรารอดตามชั้นที่นั่ง / 객실 등급별 생존율
print(df.groupby("Pclass")["Survived"].mean().round(4))
df.groupby("Pclass")["Survived"].mean().plot(kind="bar", title="Survival rate by Pclass")
plt.tight_layout(); plt.savefig(FIG / "ti_survival_by_pclass.png"); plt.clf()

# 5) อัตรารอดตามช่วงอายุ / 연령대별 생존율
bins = [0, 12, 18, 30, 45, 60, 80]
age_group = pd.cut(df["Age"], bins=bins, labels=["0-12", "13-18", "19-30", "31-45", "46-60", "61-80"])
rate = df.groupby(age_group, observed=False)["Survived"].mean()
print(rate.round(4))
rate.plot(kind="bar", title="Survival rate by age group (missing age excluded)")
plt.tight_layout(); plt.savefig(FIG / "ti_survival_by_age.png"); plt.clf()

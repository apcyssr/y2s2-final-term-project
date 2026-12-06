from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # หน้าต่างไม่เด้ง / 창 없이 저장
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
D = BASE / "data" / "movielens"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

users = pd.read_table(D / "users.dat", sep="::", header=None, engine="python",
                      names=["user_id", "gender", "age", "occupation", "zip"])
ratings = pd.read_table(D / "ratings.dat", sep="::", header=None, engine="python",
                        names=["user_id", "movie_id", "rating", "timestamp"])
movies = pd.read_table(D / "movies.dat", sep="::", header=None, engine="python",
                       names=["movie_id", "title", "genres"], encoding="utf-8")

data = ratings.merge(users, on="user_id").merge(movies, on="movie_id")
data["liked"] = (data["rating"] >= 4).astype(int)

# 1) ภาพรวม / 개요
print("rows:", len(data), "| users:", data.user_id.nunique(), "| movies:", data.movie_id.nunique())
print("missing:\n", data.isnull().sum())
print("liked ratio:", round(data.liked.mean(), 4))

# 2) การกระจายเรตติ้ง / 평점 분포
data["rating"].value_counts().sort_index().plot(kind="bar", title="Rating distribution")
plt.savefig(FIG / "rating_dist.png"); plt.clf()

# 3) สัดส่วนที่ชอบ แยกตามเพศ / 성별 선호 비율
print(data.groupby("gender")["liked"].mean().round(4))
data.groupby("gender")["liked"].mean().plot(kind="bar", title="Liked ratio by gender")
plt.savefig(FIG / "liked_by_gender.png"); plt.clf()

# 4) สัดส่วนที่ชอบ แยกตามช่วงอายุ / 연령대별 선호 비율
data.groupby("age")["liked"].mean().plot(kind="bar", title="Liked ratio by age group")
plt.savefig(FIG / "liked_by_age.png"); plt.clf()

# 5) ประเภทหนัง: เรตติ้งเฉลี่ย / 장르별 평균 평점
g = data.assign(genre=data["genres"].str.split("|")).explode("genre")
genre_mean = g.groupby("genre")["rating"].mean().sort_values()
print(genre_mean.round(3))
genre_mean.plot(kind="barh", title="Mean rating by genre")
plt.tight_layout(); plt.savefig(FIG / "genre_mean.png"); plt.clf()

# 6) ประเภทหนังที่ชายและหญิงให้คะแนนต่างกันมากสุด / 성별 평점 차이가 큰 장르
diff = g.groupby(["genre", "gender"])["rating"].mean().unstack()
diff["F-M"] = diff["F"] - diff["M"]
print(diff.sort_values("F-M").round(3))
print("saved figures to:", FIG)

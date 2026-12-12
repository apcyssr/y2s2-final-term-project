from typing import Literal
from fastapi import APIRouter
from pydantic import BaseModel, Field
from .predict import predict_survival, load_metrics

router = APIRouter(prefix="/api/ml", tags=["ml"])

class Passenger(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: float = Field(ge=0, le=100)
    sibsp: int = Field(ge=0, le=10)
    parch: int = Field(ge=0, le=10)
    fare: float = Field(ge=0)
    embarked: Literal["C", "Q", "S"]
    title: Literal["Mr", "Miss", "Mrs", "Master", "Rare"]

@router.post("/predict")
def predict(p: Passenger):
    return predict_survival(**p.model_dump())

@router.get("/metrics")
def metrics():
    return load_metrics()

from typing import List
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import FileResponse
from .movielens_predict import predict_like, load_movielens_metrics, GENRES

FIG_DIR = Path(__file__).parent / "figures"
FIG_NAMES = {"rating_dist", "liked_by_gender", "liked_by_age", "genre_mean"}
TI_FIG_NAMES = {"ti_survived_count", "ti_survival_by_sex", "ti_survival_by_pclass", "ti_survival_by_age"}

class MovieInput(BaseModel):
    gender: Literal["M", "F"]
    age: Literal[1, 18, 25, 35, 45, 50, 56]
    occupation: int = Field(ge=0, le=20)
    genres: List[str] = Field(min_length=1)
    year: int = Field(ge=1900, le=2030)

@router.post("/movielens/predict")
def movielens_predict(m: MovieInput):
    bad = [g for g in m.genres if g not in GENRES]
    if bad:
        raise HTTPException(422, f"unknown genres: {bad}")
    return predict_like(m.gender, m.age, m.occupation, m.genres, m.year)

@router.get("/movielens/metrics")
def movielens_metrics():
    return load_movielens_metrics()

@router.get("/movielens/figure/{name}")
def movielens_figure(name: str):
    f = FIG_DIR / f"{name}.png"
    if name not in FIG_NAMES or not f.exists():
        raise HTTPException(404, "figure not found")
    return FileResponse(f)

@router.get("/titanic/figure/{name}")
def titanic_figure(name: str):
    """Titanic EDA 그림 (eda_titanic.py) / กราฟ EDA ของ Titanic"""
    f = FIG_DIR / f"{name}.png"
    if name not in TI_FIG_NAMES or not f.exists():
        raise HTTPException(404, "figure not found")
    return FileResponse(f)

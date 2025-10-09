import joblib
from fastapi import FastAPI
from typing import List
import pandas as pd
from pydantic import BaseModel
from app import predict, retrain  
from app.predict import make_predictions
from app.retrain import retrain_model
app = FastAPI()

#Install: pip install fastapi[all] uvicorn
#TO run app:  uvicorn main:app --reload

model = joblib.load("modelo_proyecto.joblib")

# Asignar el modelo global a los módulos predict y retrain
predict.model = model
retrain.model = model

class Input (BaseModel):
    textos: str

class TrainingInput(Input):
    labels: str


@app.post("/predict")
def predict(instances: List[Input]):
    df = pd.DataFrame([i.model_dump() for i in instances])
    pred = make_predictions(df)
    return pred


@app.post("/retrain")
def retrain(instances: List[TrainingInput]):
    df = pd.DataFrame([i.model_dump() for i in instances])
    retrain = retrain_model(df)
    return retrain
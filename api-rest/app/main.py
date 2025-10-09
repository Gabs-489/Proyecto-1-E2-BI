import dill
import sklearn
from fastapi import FastAPI, HTTPException
from typing import List
import pandas as pd
from pydantic import BaseModel
from app import predict, retrain  
from app.predict import make_predictions
from app.retrain import retrain_model
from app.preprocesador import Preprocesador
import pathlib
import os

app = FastAPI()
#Install: pip install fastapi[all] uvicorn
#TO run app:  uvicorn app.main:app --reload --port 8001

MODEL_PATH = os.path.join(os.path.dirname(__file__), "modelo_proyecto.dill")

temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

try:
    with open(MODEL_PATH, "rb") as f:
        model = dill.load(f)
    pathlib.PosixPath = temp

except FileNotFoundError:
    model = None
    print("Advertencia: El modelo 'modelo_proyecto.dill' no se encontró.")
    

# Asignar el modelo global a los módulos predict y retrain
predict.model = model
retrain.model = model

class Input (BaseModel):
    textos: str

class TrainingInput(Input):
    labels: str


@app.post("/predict")
def predict(request: List[Input]):
    try:    
        print("Request recibida:", request) 
        texts_list = [item.textos for item in request]
        print("Lista de textos:", texts_list)
        df = pd.DataFrame({"textos": texts_list})
        print("DataFrame generado:\n", df)
        predictions = make_predictions(df)
        print("Predicciones generadas:\n", predictions)
        return {
            "predictions": predictions,
            "total": len(predictions)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain")
def retrain(instances: List[TrainingInput]):
    df = pd.DataFrame([i.model_dump() for i in instances])
    print(df)
    retrain = retrain_model(df)
    return retrain

import __main__
import platform
from fastapi import FastAPI, HTTPException
from typing import List
import pandas as pd
from pydantic import BaseModel
import os
import app 
from app import shared
from app.predict import make_predictions
from app.retrain import retrain_model




app = FastAPI()
#Install: pip install fastapi[all] uvicorn
#TO run app:  uvicorn app.main:app --reload --port 8001

if platform.system() == 'Windows':
    # Reemplazar PosixPath con WindowsPath
    import pathlib
    pathlib.PosixPath = pathlib.WindowsPath

import cloudpickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "pipeline.cloudpkl")

# Cargar el modelo al iniciar la aplicación

try:
    print("Cargando el modelo desde:", MODEL_PATH)
    with open(MODEL_PATH, 'rb') as f:
        shared.model = cloudpickle.load(f)
        print("Preprocesador cargado:", type(shared.model.named_steps["preprocesador"]))

    print("Modelo cargado correctamente:", type(shared.model))
except FileNotFoundError:
    shared.model = None
    print("Advertencia: El modelo 'pipeline.cloudpkl' no se encontró.")




class Input (BaseModel):
    textos: str

class TrainingInput(Input):
    labels: str


@app.post("/predict")
def predict(request: List[Input]):
    try:    
        print("Request recibida:", request) 
        texts_list = [item.textos for item in request]
        df = pd.DataFrame({"textos": texts_list})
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

    retrain = retrain_model(df)
    print(retrain)
    metrics = retrain['metrics']
    print("Metricas:" ,metrics)

    for key, value in metrics.items():
        if isinstance(value, dict) and 'f1-score' in value:
            value['f1score'] = value.pop('f1-score')

    # Resultado final
    print("Metricas2:" ,metrics)

    result = [metrics]
    return result
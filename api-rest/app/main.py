import os
import joblib
from fastapi import FastAPI, HTTPException
from typing import List
import pandas as pd
from pydantic import BaseModel
from app import predict, retrain  
from app.predict import make_predictions
from app.retrain import retrain_model
app = FastAPI()

#Install: pip install fastapi[all] uvicorn
#TO run app:  uvicorn app.main:app --reload --port 8001

MODEL_PATH = os.path.join(os.path.dirname(__file__), "modelo_proyecto.joblib")

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None
    print("Advertencia: El modelo 'modelo_proyecto.joblib' no se encontró.")
    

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
        texts_list = [item.text for item in request.texts]

        df = pd.DataFrame({"text": texts_list})
    
        predictions = make_predictions(df)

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
    return retrain
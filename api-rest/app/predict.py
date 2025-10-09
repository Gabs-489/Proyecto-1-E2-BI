import joblib
import pandas as pd

# El modelo se asignará dinámicamente desde main.py
model = None

def make_predictions(df: pd.DataFrame):
    if model is None:
        raise ValueError("El modelo no ha sido cargado aún.")
    predictions = model.predict(df)
    return predictions.tolist()
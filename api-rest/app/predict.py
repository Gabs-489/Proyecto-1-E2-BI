import joblib
import pandas as pd

#Cargar modelo
model = joblib.load("modelo.pkl") 

def make_predictions(df: pd.DataFrame):
    predictions = model.predict(df)
    return predictions.tolist()
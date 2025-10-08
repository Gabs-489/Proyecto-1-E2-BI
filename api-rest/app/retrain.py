import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

model = joblib.load("modelo.pkl") 

def retrain_model(data: pd.DataFrame):

    #Remplazar Modelo

    #Retornar Metricas
    return None
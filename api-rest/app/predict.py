import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import spacy
import nltk
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

nltk.download('punkt')




# El modelo se asignará dinámicamente desde main.py
model = None

def make_predictions(df: pd.DataFrame):
    if model is None:
        raise ValueError("El modelo no ha sido cargado aún.")
    try:
        print("DataFrame recibido en make_predictions:\n", df)

        # Pasamos la columna 'textos' como Series al pipeline
        X = df["textos"]

        # Predecimos
        print("Inciar Predicciones")
        predictions = model.predict(X)
        probs = model.predict_proba(X)
        print("Predicciones realizadas")

        # Extraemos el clasificador final
        final_model = model.named_steps["modelo"]

        indices = [list(final_model.classes_).index(c) for c in predictions]
        probs_predicha = probs[np.arange(len(predictions)), indices]

        resultados = pd.DataFrame({
            "texto": df['textos'],
            "prediccion": predictions,
            "probabilidad": probs_predicha
        })
        print("Predicciones finales:\n", resultados)


        return resultados
    except Exception as e:
        print("Error en make_predictions:", e)
        raise
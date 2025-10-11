

import numpy as np

import pandas as pd
from fastapi import HTTPException

from app import shared

import nltk
# Punkt permite separar un texto en frases.
nltk.download('punkt')
nltk.download('punkt_tab')




# El shared.modelo se asignará dinámicamente desde main.py


def make_predictions(df: pd.DataFrame):
    if shared.model is None:
        raise ValueError("El modelo no ha sido cargado aún.")

    print("DataFrame recibido en make_predictions:\n", df)

    X = df["textos"]
    print("Textos para predecir:", X.tolist())

    try:
        print("Iniciar Predicciones")
        predictions = shared.model.predict(X)
        print("Predicciones obtenidas:", predictions)
    except Exception as e:
        import traceback
        print("Error en predict():")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error en predict(): {str(e)}")

    try:
        probs = shared.model.predict_proba(X)
        print("Probabilidades obtenidas:", probs)
    except Exception as e:
        import traceback
        print("Error en predict_proba():")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error en predict_proba(): {str(e)}")

    try:
        final_model = shared.model.named_steps["modelo"]
        indices = [list(final_model.classes_).index(c) for c in predictions]
        probs_predicha = probs[np.arange(len(predictions)), indices]

        resultados = pd.DataFrame({
            "texto": df['textos'],
            "prediccion": predictions,
            "probabilidad": probs_predicha
        })
        print("Predicciones finales:\n", resultados)

        return resultados.to_dict(orient="records")
    except Exception as e:
        import traceback
        print("Error al construir resultados:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error al construir resultados: {str(e)}")

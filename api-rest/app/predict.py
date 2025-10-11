

import numpy as np

import pandas as pd
from fastapi import HTTPException
from sklearn import pipeline

from app import shared

import nltk
# Punkt permite separar un texto en frases.
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords', quiet=True)


import spacy; nlp = spacy.load('es_core_news_sm')






# El shared.modelo se asignará dinámicamente desde main.py


def make_predictions(df: pd.DataFrame):
    if shared.model is None:
        raise ValueError("El modelo no ha sido cargado aún.")

    print("📥 DataFrame recibido en make_predictions:\n", df)

    X = df["textos"]
    print("📝 Textos para predecir:", X.tolist())

    try:

        # Paso 6: Predicción
        predictions = shared.model.predict(df[["textos"]])
        print("🎯 Predicciones:", predictions.tolist())

        # Paso 7: Probabilidades
        probs = shared.model.predict_proba(df[["textos"]])
        print("📈 Probabilidades:", probs.tolist())

        # Paso 8: Probabilidad de la clase predicha
        indices = [list(shared.model.classes_).index(c) for c in predictions]
        probs_predicha = probs[np.arange(len(predictions)), indices]

        resultados = pd.DataFrame({
            "texto": df["textos"],
            "prediccion": predictions,
            "probabilidad": probs_predicha
        })
        print("✅ Resultados finales:\n", resultados)

        return resultados.to_dict(orient="records")

    except Exception as e:
        import traceback
        print("❌ Error durante la predicción:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error en make_predictions(): {str(e)}")

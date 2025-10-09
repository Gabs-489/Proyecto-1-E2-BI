import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
import spacy
import nltk
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

nltk.download('punkt')


# El modelo se asignará desde main.py
model = None

def retrain_model(data: pd.DataFrame):

    global model

    if model is None:
        raise ValueError("El modelo no ha sido cargado aún.")


    # División para evaluación
    X = data["textos"]
    y = data["labels"]

    #dejar conjunto de validacion 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Reentrenar completamente el pipeline
    model.fit(X_train, y_train)

    # Evaluación del modelo
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Guardar el nuevo modelo (reemplaza el anterior)
    joblib.dump(model, "modelo_proyecto.joblib")


    return {
        "mensaje": "Modelo reentrenado y actualizado exitosamente.",
        "metrics": report
    }
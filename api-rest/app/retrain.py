from sklearn import pipeline
import cloudpickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score



import pandas as pd
from app import shared




# El modelo se asignará desde main.py


def retrain_model(data: pd.DataFrame):

    global model

    if shared.model is None:
        raise ValueError("El modelo no ha sido cargado aún.")


    # División para evaluación
    X = data["textos"]
    y = data["labels"]

    #dejar conjunto de validacion 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Reentrenar completamente el pipeline
    shared.model.fit(X_train, y_train)

    # Evaluación del modelo
    y_pred = shared.model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Guardar el nuevo modelo (reemplaza el anterior)
    with open('pipeline.cloudpkl', mode='wb') as file:

        cloudpickle.dump(shared.model, file)


    return {
        "mensaje": "Modelo reentrenado y actualizado exitosamente.",
        "metrics": report
    }
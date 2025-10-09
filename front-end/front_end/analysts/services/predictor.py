import pandas as pd
import requests

BACKEND_URL = "http://127.0.0.1:8001/predict" 

def predict_opinion(csv_file=None, xlsx_file=None, text_input=None):
    try:
        if text_input:
            datos = generate_body_from_text(text_input)

        elif csv_file:
            datos = generate_body_from_csv(csv_file)

        elif xlsx_file:
            datos = generate_body_from_xlsx(xlsx_file)

        else:
            return "Error en los datos"

        headers = {
            "Content-Type": "application/json"
        }
        print(datos)
        
        response = requests.post(
            BACKEND_URL, 
            json=datos, 
            headers=headers,
            timeout=60
        )
        
        
        if response.status_code == 200:
            return response.json().get("predictions", "Sin resultado")
        else:
            print("Error 1")
            return f"Error en el backend: {response.status_code}"
    
    except requests.exceptions.RequestException as e:
        print("Error 2")
        return f"Error de conexión: {e}"


def generate_body_from_text(text_input):
    texts_list = [{"texto": line.strip()} for line in text_input.split('\n') if line.strip()]
    
    return {
        "textos": texts_list
    }


def generate_body_from_csv(csv_file, text_column="textos"):

    df = pd.read_csv(csv_file)
    
    if text_column not in df.columns:
        raise ValueError(f"La columna '{text_column}' no existe en el CSV")
    
    texts_list = [{"texto": str(text)} for text in df[text_column].fillna("")]
    
    return {
        "textos": texts_list
    }


def generate_body_from_xlsx(xlsx_file, text_column="textos", sheet_name=0):

    df = pd.read_excel(xlsx_file, sheet_name=sheet_name)
    
    if text_column not in df.columns:
        raise ValueError(f"La columna '{text_column}' no existe en el Excel")
    
    texts_list = [{"texto": str(text)} for text in df[text_column].fillna("")]
    
    return {
        "textos": texts_list
    }
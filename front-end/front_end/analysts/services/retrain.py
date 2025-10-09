import pandas as pd
import requests

BACKEND_URL = "http://127.0.0.1:8001/retrain" 

def retrain_model(csv_file=None, xlsx_file=None):
    try:
        if csv_file:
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

def generate_body_from_csv(csv_file, text_column="textos", label_column="labels"):
    df = pd.read_csv(csv_file)
    
    if text_column not in df.columns:
        raise ValueError(f"La columna '{text_column}' no existe en el CSV")

    if label_column not in df.columns:
        raise ValueError(f"La columna '{label_column}' no existe en el CSV")
    
    has_labels = label_column in df.columns
        
    texts_list = []
    for idx, row in df.iterrows():
        item = {"textos": str(row[text_column]) if pd.notna(row[text_column]) else ""}
        if has_labels and pd.notna(row[label_column]):
            item["labels"] = str(row[label_column])
        texts_list.append(item)
    
    return texts_list

def generate_body_from_xlsx(xlsx_file, text_column="textos", label_column="labels", sheet_name=0):

    df = pd.read_excel(xlsx_file, sheet_name=sheet_name)
    
    if text_column not in df.columns:
        raise ValueError(f"La columna '{text_column}' no existe en el Excel")
    
    if label_column not in df.columns:
        raise ValueError(f"La columna '{label_column}' no existe en el Excel")
    
    has_labels = label_column in df.columns
    
    texts_list = []
    for idx, row in df.iterrows():
        item = {"textos": str(row[text_column]) if pd.notna(row[text_column]) else ""}
        if has_labels and pd.notna(row[label_column]):
            item["labels"] = str(row[label_column])
        texts_list.append(item)
    
    return texts_list


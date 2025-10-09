import requests

BACKEND_URL = "http://127.0.0.1:8001/api/predict" 

def predict_opinion(css_file=None, xlsx_file=None, text_input=None):
    try:
        files = {}
        data = {}

        if text_input:
            data["text_input"] = text_input

        if css_file:
            files["csv_file"] = (css_file.name, css_file.read(), css_file.content_type)

        if xlsx_file:
            files["xlsx_file"] = (xlsx_file.name, xlsx_file.read(), xlsx_file.content_type)

        response = requests.post(BACKEND_URL, data=data, files=files, timeout=30)

        if response.status_code == 200:
            return response.json().get("prediction", "Sin resultado")
        else:
            return f"Error en el backend: {response.status_code}"

    except requests.exceptions.RequestException as e:
        return f"Error de conexión: {e}"

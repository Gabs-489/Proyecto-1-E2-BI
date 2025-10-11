import csv
from django.shortcuts import render
from django.contrib import messages
from django.http import HttpResponse

from analysts.services.retrain import retrain_model
from .forms import PredictForm, PredictFormRe
from .services.predictor import predict_opinion



def home(request):
    return render(request, 'home.html')

def predict(request):
    result = None
    if request.method == 'POST':
        form = PredictForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                result = predict_opinion(
                    csv_file=form.cleaned_data.get('csv_file'),
                    xlsx_file=form.cleaned_data.get('xlsx_file'),
                    text_input=form.cleaned_data.get('text_input')
                )
                print("El resultado \n", result)
                if isinstance(result, (list, dict)) or (isinstance(result, str) and "Error" not in result):
                    print("Identifica instancia")
                    request.session['resultado_prediccion'] = result
                    return redirect('results_predict')
            except Exception as e:
                messages.error(request, str(e))
    else:   
        form = PredictForm()
    return render(request, 'predict.html', {'form': form, 'result': result})


RESULTS = [
    {'text': 'La educación es clave para el desarrollo.', 'ods': 'ODS 4', 'confidence': 92.5},
    {'text': 'Necesitamos energía limpia y accesible.', 'ods': 'ODS 7', 'confidence': 87.3},
    {'text': 'Reducir la pobreza extrema es urgente.', 'ods': 'ODS 1', 'confidence': 94.1},
]

def resultado_pred(request):
    results = request.session.get('resultado_prediccion', [])

    if request.GET.get('download') == 'csv':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="predicciones.csv"'
        writer = csv.writer(response)
        writer.writerow(['Texto', 'ODS Predicho', 'Confianza (%)'])
        for row in RESULTS:
            writer.writerow([row['text'], row['ods'], row['confidence']])
        return response

    return render(request, 'results_pred.html', {'results': RESULTS})

def retrain(request):
    result = None
    if request.method == 'POST':
        try:
            form = PredictFormRe(request.POST, request.FILES)
            if form.is_valid():
                result = retrain_model(
                    csv_file=form.cleaned_data.get('csv_file'),
                    xlsx_file=form.cleaned_data.get('xlsx_file')
                )

                if isinstance(result, (list, dict)) or (isinstance(result, str) and "Error" not in result):
                    print("El resultado \n", result)
                    request.session['resultado_retrain'] = result
                    return redirect('results_retrain')

        except Exception as e:
            messages.error(request, str(e)) 
    else:
        form = PredictFormRe()
    return render(request, 'retrain.html', {'form': form, 'result': result})

RESULTADO= [
    {'1': {'precision': 1.0, 'recall': 0.5, 'f1score': 0.6666666666666666, 'support': 4.0}, 
     '3': {'precision': 1.0, 'recall': 1.0, 'f1score': 1.0, 'support': 7.0}, 
     '4': {'precision': 0.8181818181818182, 'recall': 1.0, 'f1score': 0.9, 'support': 9.0}, 
     'accuracy': 0.9, 
     'macro avg': {'precision': 0.9393939393939394, 'recall': 0.8333333333333334, 'f1score': 0.8555555555555555, 'support': 20.0}, 
     'weighted avg': {'precision': 0.9181818181818182, 'recall': 0.9, 'f1score': 0.8883333333333333, 'support':20.0}}
]

def resultado_retrain(request):
    resultado = request.session.get('resultado_prediccion', 'Sin resultado')
    if request.GET.get('download') == 'csv':
        resultado = RESULTADO[0]
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="metricas_retrain.csv"'
        writer = csv.writer(response)
        writer.writerow(['Etiqueta', 'Precisión', 'Recall', 'F1-Score', 'Soporte'])

        for label, valores in resultado.items():
            if label == 'accuracy':
                writer.writerow(['Accuracy', '', '', '', f"{valores:.2f}"])
            else:
                writer.writerow([
                    label,
                    f"{valores['precision']:.2f}",
                    f"{valores['recall']:.2f}",
                    f"{valores['f1score']:.2f}",
                    f"{valores['support']:.0f}"
                ])
        return response
    resultado = RESULTADO[0]
    return render(request, 'resultado_retrain.html', {'resultado': resultado})
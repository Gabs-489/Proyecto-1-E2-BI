import csv
from django.shortcuts import render,redirect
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
                if isinstance(result, (list, dict)) or (isinstance(result, str) and "Error" not in result):
                    request.session['resultado_prediccion'] = result
                    return redirect('results_predict')
            except Exception as e:
                messages.error(request, str(e))
    else:   
        form = PredictForm()
    return render(request, 'predict.html', {'form': form, 'result': result})



def resultado_pred(request):
    results = request.session.get('resultado_prediccion', [])

    if request.GET.get('download') == 'csv':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="predicciones.csv"'
        writer = csv.writer(response)
        writer.writerow(['Texto', 'ODS Predicho', 'Confianza (%)'])
        for row in results:
            writer.writerow([row['texto'], row['prediccion'], row['probabilidad']])
        return response

    return render(request, 'results_pred.html', {'results': results})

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
                    request.session['resultado_retrain'] = result
                    return redirect('results_retrain')

        except Exception as e:
            messages.error(request, str(e)) 
    else:
        form = PredictFormRe()
    return render(request, 'retrain.html', {'form': form, 'result': result})


def resultado_retrain(request):
    resultado = request.session.get('resultado_retrain', [])
    if request.GET.get('download') == 'csv':
        resultado = resultado[0]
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
    resultado = resultado[0]
    return render(request, 'resultado_retrain.html', {'resultado': resultado})
from django.shortcuts import render
from .forms import PredictForm
from .services.predictor import predict_opinion



def home(request):
    return render(request, 'home.html')

def predict(request):
    result = None
    if request.method == 'POST':
        form = PredictForm(request.POST, request.FILES)
        if form.is_valid():
            result = predict_opinion(
                css_file=form.cleaned_data.get('css_file'),
                xlsx_file=form.cleaned_data.get('xlsx_file'),
                text_input=form.cleaned_data.get('text_input')
            )
    else:
        form = PredictForm()
    return render(request, 'predict.html', {'form': form, 'result': result})


def retrain(request):
    return render(request, 'retrain.html')
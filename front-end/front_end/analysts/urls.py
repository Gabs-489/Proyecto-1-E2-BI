from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict, name='predict'),
    path('predict/results', views.resultado_pred, name='results_predict'),
    path('retrain/', views.retrain, name='retrain'),
    path('retrain/results', views.resultado_retrain, name='results_retrain'),
]

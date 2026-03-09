from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('upload/', views.upload_scans, name='upload_scans'),
    path('results/', views.results, name='results'),
]

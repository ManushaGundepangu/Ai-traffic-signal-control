from django.contrib import admin
from django.urls import path
from monitor.views import dashboard_view, junction_view, results_view, upload_view, upload_junction_view

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', dashboard_view, name='dashboard'),
    path('junction/', junction_view, name='junction'),
    path('results/', results_view, name='results'),
    path('upload/', upload_view, name='upload'),
    path('upload-junction/', upload_junction_view, name='upload_junction'),
]
from django.urls import path
from . import views
from .views_spa import pipeline_spa, delete_experiment, predict_view, save_model_view, delete_saved_model_view
from .views_download import download_model, download_results, get_charts_data, get_roc_data
from .views_projects import home_view, project_list, project_create, project_detail, project_delete, new_experiment
from .views_profile import profile_view
from .views_datasets import dataset_list, dataset_upload, dataset_delete

urlpatterns = [
    # Home dashboard
    path('', home_view, name='home'),

    # Pipeline SPA
    path('pipeline/', pipeline_spa, name='pipeline_spa'),
    path('pipeline/delete/', delete_experiment, name='delete_experiment'),
    path('pipeline/new/', new_experiment, name='new_experiment'),
    path('pipeline/new/<int:project_id>/', new_experiment, name='new_experiment_for_project'),
    path('reset/', views.reset_pipeline, name='reset'),

    # Predict
    path('predict/', predict_view, name='predict'),
    path('predict/saved-models/<int:model_id>/delete/', delete_saved_model_view, name='delete_saved_model'),

    # Save trained model from experiment
    path('experiments/<int:exp_id>/save/', save_model_view, name='save_model'),

    # Profile
    path('profile/', profile_view, name='profile'),

    # Projects
    path('projects/', project_list, name='project_list'),
    path('projects/new/', project_create, name='project_create'),
    path('projects/<int:project_id>/', project_detail, name='project_detail'),
    path('projects/<int:project_id>/delete/', project_delete, name='project_delete'),

    # Dataset library
    path('api/datasets/', dataset_list, name='dataset_list'),
    path('api/datasets/upload/', dataset_upload, name='dataset_upload'),
    path('api/datasets/<int:dataset_id>/delete/', dataset_delete, name='dataset_delete'),

    # Downloads and chart data
    path('download/model/<int:experiment_id>/', download_model, name='download_model'),
    path('download/results/<int:experiment_id>/', download_results, name='download_results'),
    path('api/charts/<int:experiment_id>/', get_charts_data, name='charts_data'),
    path('api/roc/<int:experiment_id>/', get_roc_data, name='roc_data'),
]

from django.urls import path
from . import views

urlpatterns = [
    path('', views.landing_page, name='landing'),
    path('home/', views.home, name='home'),
    path('profile/', views.profile, name='profile'),
    path('register/', views.user_register, name='register'),
    path('login/', views.user_login, name='login'),
    path('logout/', views.user_logout, name='logout'),
    path('step1/', views.step1_upload, name='step1'),
    path('step2/', views.step2_target, name='step2'),
    path('step3/', views.step3_processing, name='step3'),
    path('step4/', views.step4_features, name='step4'),
    path('step5/', views.step5_models, name='step5'),
    path('step6/', views.step6_results, name='step6'),
    path('train-models/', views.train_models_ajax, name='train_models_ajax'),
    path('training-progress/', views.get_training_progress, name='training_progress'),
    path('save-model/<int:experiment_id>/', views.save_model, name='save_model'),
    path('download-model/<int:experiment_id>/', views.download_model, name='download_model'),
    path('reset/', views.reset_session, name='reset'),
    
    # Pretrained models
    path('pretrained-models/', views.pretrained_models_list, name='pretrained_models'),
    path('upload-pretrained/', views.upload_pretrained_model, name='upload_pretrained'),
    path('delete-pretrained/<int:model_id>/', views.delete_pretrained_model, name='delete_pretrained'),
    path('predict/<int:model_id>/', views.make_prediction, name='make_prediction'),
    path('prediction-history/<int:model_id>/', views.prediction_history, name='prediction_history'),
    
    # Analytics and comparison
    path('compare/', views.compare_experiments, name='compare_experiments'),
    path('analytics/', views.analytics_dashboard, name='analytics_dashboard'),
    path('export/<int:experiment_id>/', views.export_experiment, name='export_experiment'),
    
    # Projects
    path('projects/', views.projects_list, name='projects_list'),
    path('projects/create/', views.project_create, name='project_create'),
    path('projects/<int:project_id>/', views.project_detail, name='project_detail'),
    path('projects/<int:project_id>/edit/', views.project_edit, name='project_edit'),
    path('projects/<int:project_id>/delete/', views.project_delete, name='project_delete'),
    path('projects/<int:project_id>/compare/', views.project_compare, name='project_compare'),
    path('projects/<int:project_id>/upload-dataset/', views.project_upload_dataset, name='project_upload_dataset'),
    
    # API
    path('api/projects/<int:project_id>/datasets/', views.project_datasets_api, name='project_datasets_api'),
    
    # Media files
    path('media/<path:filename>/', views.serve_media_file, name='serve_media'),
    
    # Dashboards
    path('dashboards/', views.dashboards_list, name='dashboards_list'),
    path('dashboards/create/', views.dashboard_create, name='dashboard_create'),
    path('dashboards/<int:dashboard_id>/', views.dashboard_view, name='dashboard_view'),
    path('dashboards/<int:dashboard_id>/builder/', views.dashboard_builder, name='dashboard_builder'),
    path('dashboards/<int:dashboard_id>/edit/', views.dashboard_edit, name='dashboard_edit'),
    path('dashboards/<int:dashboard_id>/delete/', views.dashboard_delete, name='dashboard_delete'),
    
    # Dashboard Widgets
    path('dashboards/<int:dashboard_id>/widget/add/', views.widget_add, name='widget_add'),
    path('widgets/<int:widget_id>/edit/', views.widget_edit, name='widget_edit'),
    path('widgets/<int:widget_id>/delete/', views.widget_delete, name='widget_delete'),
    path('widgets/<int:widget_id>/update-layout/', views.widget_update_layout, name='widget_update_layout'),
    path('widgets/<int:widget_id>/data/', views.widget_data_api, name='widget_data_api'),
]

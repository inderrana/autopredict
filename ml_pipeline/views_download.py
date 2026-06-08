from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404
from django.contrib.auth.decorators import login_required
from .models import MLExperiment
import pickle
import json


@login_required
def download_model(request, experiment_id):
    """Download the best trained model as pickle file"""
    experiment = get_object_or_404(MLExperiment, id=experiment_id)
    
    if not experiment.trained_model:
        return HttpResponse("No trained model available", status=404)
    
    response = HttpResponse(experiment.trained_model, content_type='application/octet-stream')
    response['Content-Disposition'] = f'attachment; filename="model_exp{experiment_id}_{experiment.best_model}.pkl"'
    return response


@login_required
def download_results(request, experiment_id):
    """Download experiment results as JSON"""
    experiment = get_object_or_404(MLExperiment, id=experiment_id)
    
    results_data = {
        'experiment_id': experiment.id,
        'experiment_name': experiment.name,
        'created_at': experiment.created_at.isoformat(),
        'target_column': experiment.target_column,
        'features': experiment.feature_columns,
        'models': experiment.selected_models,
        'results': experiment.results,
        'best_model': experiment.best_model,
        'best_score': experiment.best_score,
    }
    
    response = HttpResponse(json.dumps(results_data, indent=2), content_type='application/json')
    response['Content-Disposition'] = f'attachment; filename="results_exp{experiment_id}.json"'
    return response


@login_required
def get_charts_data(request, experiment_id):
    """Get data for charts visualization"""
    experiment = get_object_or_404(MLExperiment, id=experiment_id)
    
    if not experiment.results:
        return JsonResponse({'error': 'No results available'}, status=404)
    
    # Prepare chart data
    model_names = []
    accuracies = []
    f1_scores = []
    precisions = []
    recalls = []
    
    for model_name, metrics in experiment.results.items():
        model_names.append(model_name)
        accuracies.append(metrics.get('accuracy', 0))
        f1_scores.append(metrics.get('f1', 0))
        precisions.append(metrics.get('precision', 0))
        recalls.append(metrics.get('recall', 0))
    
    chart_data = {
        'models': model_names,
        'accuracy': accuracies,
        'f1': f1_scores,
        'precision': precisions,
        'recall': recalls,
    }
    
    return JsonResponse(chart_data)


@login_required
def get_roc_data(request, experiment_id):
    """Return per-model ROC curve data for Chart.js line chart"""
    experiment = get_object_or_404(MLExperiment, id=experiment_id)
    return JsonResponse(experiment.roc_curve_data or {})

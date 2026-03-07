from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse, HttpResponse
from .models import MLExperiment, Dataset, Project, SavedModel
from .forms import (
    UploadCSVForm, TargetColumnForm, ProcessingOptionsForm,
    FeatureSelectionForm, ModelSelectionForm, MetricSelectionForm
)
from .ml_utils import process_data, run_ml_models
import pandas as pd
import pickle
import json
import base64



@login_required
def delete_experiment(request):
    """Delete the current experiment and clear session (without logging out)"""
    if request.method == 'POST':
        experiment_id = request.session.get('experiment_id')
        if experiment_id:
            try:
                MLExperiment.objects.filter(id=experiment_id).delete()
            except Exception:
                pass
        if 'experiment_id' in request.session:
            del request.session['experiment_id']
    return redirect('pipeline_spa')


@login_required
def pipeline_spa(request):
    """Single Page Application view for ML Pipeline (7-step wizard)"""
    project_id_get = request.GET.get('project_id')

    experiment_id = request.session.get('experiment_id')
    experiment = None
    data_preview = None
    columns = []
    feature_columns = []

    if experiment_id:
        try:
            experiment = MLExperiment.objects.select_related('dataset', 'project').get(id=experiment_id)
            csv_file = experiment.effective_csv_file
            df = pd.read_csv(csv_file.path)
            data_preview = df.head(10).to_html(classes='table table-striped table-sm', index=False)
            columns = df.columns.tolist()
            if experiment.target_column:
                feature_columns = [col for col in columns if col != experiment.target_column]
        except Exception:
            experiment = None
            if 'experiment_id' in request.session:
                del request.session['experiment_id']

    if request.method == 'POST':
        step = request.POST.get('step')
        project_id_post = request.POST.get('project_id') or project_id_get

        if step == '1':
            dataset_id = request.POST.get('dataset_id')
            if dataset_id:
                try:
                    dataset = Dataset.objects.get(id=dataset_id, user=request.user)
                    exp_name = request.POST.get('name', f'Experiment from {dataset.name}')
                    experiment = MLExperiment.objects.create(name=exp_name, dataset=dataset, current_step=2)
                    if project_id_post:
                        try:
                            experiment.project = Project.objects.get(id=project_id_post, user=request.user)
                            experiment.save()
                        except Project.DoesNotExist:
                            pass
                    request.session['experiment_id'] = experiment.id
                    return redirect('pipeline_spa')
                except Dataset.DoesNotExist:
                    messages.error(request, 'Dataset not found.')
            else:
                form = UploadCSVForm(request.POST, request.FILES)
                if form.is_valid():
                    experiment = form.save(commit=False)
                    csv_file = request.FILES.get('csv_file')
                    dataset_name = request.POST.get('dataset_name', '').strip() or (
                        csv_file.name if csv_file else 'Unnamed'
                    )
                    if csv_file:
                        csv_file.seek(0)
                        try:
                            df_preview = pd.read_csv(csv_file)
                            csv_file.seek(0)
                            dataset = Dataset.objects.create(
                                user=request.user,
                                name=dataset_name,
                                csv_file=csv_file,
                                row_count=len(df_preview),
                                column_count=len(df_preview.columns),
                                columns_info=df_preview.columns.tolist(),
                            )
                            experiment.dataset = dataset
                            experiment.csv_file = None
                        except Exception:
                            pass
                    if project_id_post:
                        try:
                            experiment.project = Project.objects.get(id=project_id_post, user=request.user)
                        except Project.DoesNotExist:
                            pass
                    experiment.current_step = 2
                    experiment.save()
                    request.session['experiment_id'] = experiment.id
                    return redirect('pipeline_spa')

        elif step == '2' and experiment:
            df = pd.read_csv(experiment.effective_csv_file.path)
            form = TargetColumnForm(request.POST, columns=df.columns.tolist())
            if form.is_valid():
                experiment.target_column = form.cleaned_data['target_column']
                experiment.current_step = 3
                experiment.save()
                return redirect('pipeline_spa')

        elif step == '3' and experiment:
            form = ProcessingOptionsForm(request.POST)
            if form.is_valid():
                experiment.processing_options = dict(form.cleaned_data)
                experiment.current_step = 4
                experiment.save()
                return redirect('pipeline_spa')

        elif step == '4' and experiment:
            selected_features = request.POST.getlist('selected_features')
            if selected_features:
                experiment.feature_columns = selected_features
                experiment.current_step = 5
                experiment.save()
                return redirect('pipeline_spa')
            else:
                messages.error(request, 'Please select at least one feature.')

        elif step == '5' and experiment:
            # Train / Test split configuration
            # test_size_pct is the hidden input updated by JS (0 = 100% training, 5-50 = %)
            try:
                raw = request.POST.get('test_size_pct') or request.POST.get('test_size', '20')
                pct = float(raw)
                test_size = 0.0 if pct <= 0 else pct / 100.0  # 20 → 0.2, 0 → 0.0 (all train)
                if not (0.0 <= test_size < 1.0):
                    test_size = 0.2
            except (ValueError, TypeError):
                test_size = 0.2
            experiment.test_size = test_size
            experiment.current_step = 6
            experiment.save()
            return redirect('pipeline_spa')

        elif step == '6' and experiment:
            selected_models_list = request.POST.getlist('selected_models')
            if selected_models_list:
                # Parse per-model hyperparameters (fields named mp_{ModelName}_{param})
                parsed_params = {}
                for key, val in request.POST.items():
                    if key.startswith('mp_'):
                        parts = key[3:].split('_', 1)  # mp_RandomForest_n_estimators → ['RandomForest', 'n_estimators']
                        if len(parts) == 2:
                            model_key, param_name = parts
                            parsed_params.setdefault(model_key, {})[param_name] = val
                experiment.selected_models = selected_models_list
                experiment.model_params = parsed_params
                experiment.current_step = 7
                experiment.save()
                return redirect('pipeline_spa')
            else:
                messages.error(request, 'Please select at least one model.')

        elif step == '7' and experiment:
            selected_metrics = request.POST.getlist('metrics')
            if not selected_metrics:
                selected_metrics = ['accuracy', 'precision', 'recall', 'f1']
            try:
                df = pd.read_csv(experiment.effective_csv_file.path)
                X, y = process_data(
                    df, experiment.target_column, experiment.feature_columns,
                    experiment.processing_options or {}
                )
                ts = experiment.test_size if experiment.test_size is not None else 0.2
                results, best_model, best_score, model_pickle, roc_data = run_ml_models(
                    X, y, experiment.selected_models, selected_metrics, test_size=ts,
                    model_params=experiment.model_params or {}
                )
                experiment.results = results
                experiment.best_model = best_model
                experiment.best_score = best_score
                experiment.trained_model = model_pickle
                experiment.roc_curve_data = roc_data
                experiment.save()
            except Exception as e:
                messages.error(request, f'Error running models: {e}')
            return redirect('pipeline_spa')

    # Build form objects for template
    step2_form = TargetColumnForm(columns=columns) if columns else None
    step3_form = ProcessingOptionsForm()
    step4_form = FeatureSelectionForm(features=feature_columns) if feature_columns else None

    user_datasets = list(
        Dataset.objects.filter(user=request.user)
        .values('id', 'name', 'row_count', 'column_count', 'created_at')
    )
    user_projects = list(Project.objects.filter(user=request.user).values('id', 'name'))

    # Handle legacy completed experiments (current_step=6 with results from old 6-step pipeline)
    current_step = experiment.current_step if experiment else 1
    if experiment and current_step == 6 and experiment.results:
        current_step = 7

    return render(request, 'ml_pipeline/pipeline_spa.html', {
        'experiment': experiment,
        'data_preview': data_preview,
        'current_step': current_step,
        'columns': columns,
        'feature_columns': feature_columns,
        'step2_form': step2_form,
        'step3_form': step3_form,
        'step4_form': step4_form,
        'results': experiment.results if experiment and experiment.results else None,
        'user_datasets': user_datasets,
        'user_projects': user_projects,
        'project_id': (
            experiment.project_id if experiment and experiment.project_id
            else (int(project_id_get) if project_id_get else None)
        ),
        'test_size_pct': int((experiment.test_size or 0.2) * 100) if experiment else 20,
    })


@login_required
def save_model_view(request, exp_id):
    """Save the best trained model from an experiment to a project"""
    if request.method != 'POST':
        return redirect('pipeline_spa')

    experiment = get_object_or_404(MLExperiment, id=exp_id, project__user=request.user)

    if not experiment.trained_model:
        messages.error(request, 'No trained model found for this experiment. Run the pipeline first.')
        return redirect('pipeline_spa')

    model_name = request.POST.get('model_name', '').strip()
    if not model_name:
        model_name = f"{experiment.best_model or 'Model'} – {experiment.name}"

    description = request.POST.get('description', '').strip()

    SavedModel.objects.create(
        user=request.user,
        project=experiment.project,
        experiment=experiment,
        name=model_name,
        description=description,
        algorithm=experiment.best_model or '',
        feature_columns=experiment.feature_columns or [],
        target_column=experiment.target_column or '',
        score=experiment.best_score,
        metric=experiment.metric_name or '',
        trained_model=bytes(experiment.trained_model),
    )

    messages.success(request, f'Model "{model_name}" saved successfully! Find it on the Predict page.')
    return redirect('pipeline_spa')


@login_required
def delete_saved_model_view(request, model_id):
    """Delete a saved model"""
    if request.method == 'POST':
        sm = get_object_or_404(SavedModel, id=model_id, user=request.user)
        sm.delete()
        messages.success(request, 'Saved model deleted.')
    return redirect('predict')


@login_required
def predict_view(request):
    """Predict on new data using an uploaded or project-trained model"""
    user_saved_models = (
        SavedModel.objects
        .filter(user=request.user)
        .select_related('project')
        .order_by('-created_at')
    )
    user_experiments = (
        MLExperiment.objects
        .filter(project__user=request.user)
        .exclude(trained_model=None)
        .select_related('project')
        .order_by('-created_at')
    )

    predictions_html = None
    pred_count = 0
    pred_model_name = ''
    error = None
    download_csv = None

    if request.method == 'POST':
        action = request.POST.get('action')
        csv_file = request.FILES.get('predict_csv')
        model_obj = None
        feature_cols = []

        if action == 'upload_model':
            pkl_file = request.FILES.get('model_pkl')
            if pkl_file:
                try:
                    model_obj = pickle.loads(pkl_file.read())
                    pred_model_name = 'Uploaded model'
                except Exception as e:
                    error = f'Could not load pickle model: {e}'
            else:
                error = 'Please upload a .pkl model file.'

        elif action == 'saved_model':
            sm_id = request.POST.get('saved_model_id')
            if sm_id:
                try:
                    sm = SavedModel.objects.get(id=sm_id, user=request.user)
                    model_obj = pickle.loads(bytes(sm.trained_model))
                    pred_model_name = f"{sm.name} ({sm.algorithm})"
                    feature_cols = sm.feature_columns or []
                except SavedModel.DoesNotExist:
                    error = 'Saved model not found or access denied.'
                except Exception as e:
                    error = f'Could not load saved model: {e}'
            else:
                error = 'Please select a saved model.'

        elif action == 'project_model':
            exp_id = request.POST.get('experiment_id')
            if exp_id:
                try:
                    exp = MLExperiment.objects.get(id=exp_id, project__user=request.user)
                    model_obj = pickle.loads(bytes(exp.trained_model))
                    pred_model_name = exp.best_model or 'Unknown'
                    feature_cols = exp.feature_columns or []
                except MLExperiment.DoesNotExist:
                    error = 'Experiment not found or access denied.'
                except Exception as e:
                    error = f'Could not load model: {e}'
            else:
                error = 'Please select an experiment.'

        if model_obj and csv_file and not error:
            try:
                df = pd.read_csv(csv_file)
                X = df[[c for c in feature_cols if c in df.columns]] if feature_cols else df
                X = pd.get_dummies(X)
                preds = model_obj.predict(X)
                result_df = df.copy()
                result_df['Prediction'] = preds
                predictions_html = result_df.head(25).to_html(
                    classes='table table-sm table-striped', index=False
                )
                pred_count = len(result_df)
                download_csv = base64.b64encode(result_df.to_csv(index=False).encode()).decode()
            except Exception as e:
                error = f'Prediction error: {e}'

    return render(request, 'ml_pipeline/predict.html', {
        'user_saved_models': user_saved_models,
        'user_experiments': user_experiments,
        'predictions_html': predictions_html,
        'pred_count': pred_count,
        'pred_model_name': pred_model_name,
        'error': error,
        'download_csv': download_csv,
    })


from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.decorators import login_required
from django.core.files.storage import default_storage
from django.http import JsonResponse
from django.db.models import Count, Avg
from django.db import models
from django.core.cache import cache
import polars as pl
import os
import json
import pickle
from datetime import datetime
import time

from .models import DatasetUpload, MLExperiment, PretrainedModel, Prediction, Project
from .forms import DatasetUploadForm, ProcessingOptionsForm, PretrainedModelUploadForm, PredictionInputForm, ProjectForm
from .auth_forms import UserRegisterForm, UserLoginForm
from .ml_utils import process_data, train_and_evaluate, MODELS, METRICS
from .tuning_utils import tune_model
import numpy as np

# Import project and dashboard views
from .views_projects import *


def log_training_progress(session_key, message, progress_percent):
    """Store training progress in cache"""
    cache_key = f'training_progress_{session_key}'
    progress_data = cache.get(cache_key, {'logs': [], 'progress': 0})
    progress_data['logs'].append({
        'message': message,
        'timestamp': datetime.now().strftime('%H:%M:%S')
    })
    progress_data['progress'] = progress_percent
    cache.set(cache_key, progress_data, timeout=3600)  # 1 hour


@login_required
def get_training_progress(request):
    """AJAX endpoint to get training progress"""
    cache_key = f'training_progress_{request.session.session_key}'
    progress_data = cache.get(cache_key, {'logs': [], 'progress': 0})
    return JsonResponse(progress_data)


def landing_page(request):
    """Landing page for non-authenticated users"""
    if request.user.is_authenticated:
        return redirect('home')
    return render(request, 'predictor/landing.html')


def user_register(request):
    """User registration view"""
    if request.user.is_authenticated:
        return redirect('home')
    
    if request.method == 'POST':
        form = UserRegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, f'Account created successfully! Welcome {user.username}!')
            return redirect('home')
    else:
        form = UserRegisterForm()
    
    return render(request, 'predictor/register.html', {'form': form})


def user_login(request):
    """User login view"""
    if request.user.is_authenticated:
        return redirect('home')
    
    if request.method == 'POST':
        form = UserLoginForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get('username')
            password = form.cleaned_data.get('password')
            remember_me = form.cleaned_data.get('remember_me', False)
            
            user = authenticate(request, username=username, password=password)
            if user is not None:
                login(request, user)
                
                # Set session expiry based on remember_me
                if not remember_me:
                    request.session.set_expiry(0)  # Browser session only
                else:
                    request.session.set_expiry(1209600)  # 2 weeks
                
                messages.success(request, f'Welcome back, {username}!')
                return redirect('home')
            else:
                messages.error(request, 'Invalid username or password.')
        else:
            messages.error(request, 'Please correct the errors below.')
    else:
        form = UserLoginForm()
    
    return render(request, 'predictor/login.html', {'form': form})


def user_logout(request):
    """User logout view"""
    logout(request)
    messages.info(request, 'You have been logged out.')
    return redirect('login')


@login_required
def home(request):
    """Home dashboard with user's recent experiments"""
    # Get user's experiments
    experiments = MLExperiment.objects.filter(user=request.user).order_by('-created_at')[:5]
    
    # Get statistics
    total_experiments = MLExperiment.objects.filter(user=request.user).count()
    total_datasets = DatasetUpload.objects.filter(session_key__in=experiments.values_list('dataset__session_key', flat=True)).distinct().count()
    total_models = PretrainedModel.objects.filter(user=request.user, is_active=True).count()
    total_predictions = Prediction.objects.filter(user=request.user).count()
    
    context = {
        'experiments': experiments,
        'total_experiments': total_experiments,
        'total_datasets': total_datasets,
        'total_models': total_models,
        'total_predictions': total_predictions,
    }
    return render(request, 'predictor/home.html', context)


@login_required
def profile(request):
    """User profile page with all experiments"""
    experiments = MLExperiment.objects.filter(user=request.user).order_by('-created_at')
    
    # Statistics
    total_experiments = experiments.count()
    model_counts = experiments.values('best_model').annotate(count=Count('best_model')).order_by('-count')
    
    context = {
        'experiments': experiments,
        'total_experiments': total_experiments,
        'model_counts': model_counts,
    }
    return render(request, 'predictor/profile.html', context)


@login_required
def step1_upload(request):
    """Step 1: Upload CSV file"""
    if request.method == 'POST':
        existing_dataset_id = request.POST.get('existing_dataset_id')
        project_id = request.POST.get('project_id')
        
        # Handle existing dataset selection
        if existing_dataset_id:
            try:
                dataset = DatasetUpload.objects.get(id=existing_dataset_id)
                request.session['dataset_id'] = dataset.id
                if project_id:
                    request.session['project_id'] = project_id
                
                # Load and preview data
                df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
                request.session['columns'] = df.columns
                
                messages.success(request, f'Using dataset: {dataset.display_name}')
                return redirect('step2')
            except DatasetUpload.DoesNotExist:
                messages.error(request, 'Selected dataset not found.')
        
        # Handle new file upload
        form = DatasetUploadForm(request.POST, request.FILES)
        
        if form.is_valid():
            dataset = form.save(commit=False)
            dataset.session_key = request.session.session_key or request.session.create()
            
            # If user is authenticated and project is selected, link to project
            if request.user.is_authenticated and project_id:
                try:
                    project = Project.objects.get(id=project_id, user=request.user)
                    dataset.user = request.user
                    dataset.project = project
                except Project.DoesNotExist:
                    pass
            
            dataset.save()
            
            # Store dataset ID and project ID in session
            request.session['dataset_id'] = dataset.id
            if project_id:
                request.session['project_id'] = project_id
            
            # Load and preview data
            df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
            request.session['columns'] = df.columns
            
            messages.success(request, 'File uploaded successfully!')
            return redirect('step2')
    else:
        form = DatasetUploadForm()
    
    # Get user's projects for selection
    projects = []
    selected_project_id = request.GET.get('project')
    if request.user.is_authenticated:
        projects = Project.objects.filter(user=request.user, is_active=True)
    
    return render(request, 'predictor/step1_upload.html', {
        'form': form,
        'projects': projects,
        'selected_project_id': selected_project_id
    })


@login_required
def step2_target(request):
    """Step 2: Select target column"""
    if 'dataset_id' not in request.session:
        messages.error(request, 'Please upload a dataset first.')
        return redirect('step1')
    
    dataset_id = request.session['dataset_id']
    dataset = DatasetUpload.objects.get(id=dataset_id)
    df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
    
    if request.method == 'POST':
        target_col = request.POST.get('target_col')
        if target_col:
            request.session['target_col'] = target_col
            return redirect('step3')
        else:
            messages.error(request, 'Please select a target column.')
    
    columns = df.columns
    preview = df.head().to_pandas().to_html(classes='table table-striped table-sm', index=False)
    
    return render(request, 'predictor/step2_target.html', {
        'columns': columns,
        'preview': preview
    })


@login_required
def step3_processing(request):
    """Step 3: Data processing options"""
    if 'target_col' not in request.session:
        messages.error(request, 'Please select target column first.')
        return redirect('step2')
    
    if request.method == 'POST':
        form = ProcessingOptionsForm(request.POST)
        if form.is_valid():
            auto_process = form.cleaned_data['auto_process']
            
            if auto_process:
                # Use default auto-processing options
                process_options = {
                    "num_poly": False,
                    "trans_cat_dt": True,
                    "trans_num_dt": False,
                    "trans_num_ef": False,
                    "trans_num_ew": False,
                    "repr_dummy": True,
                    "repr_woe": False,
                    "drop_cat": True
                }
            else:
                # Use custom options
                process_options = {
                    "num_poly": form.cleaned_data['num_poly'],
                    "trans_cat_dt": form.cleaned_data['trans_cat_dt'],
                    "trans_num_dt": form.cleaned_data['trans_num_dt'],
                    "trans_num_ef": form.cleaned_data['trans_num_ef'],
                    "trans_num_ew": form.cleaned_data['trans_num_ew'],
                    "repr_dummy": form.cleaned_data['repr_dummy'],
                    "repr_woe": form.cleaned_data['repr_woe'],
                    "drop_cat": form.cleaned_data['drop_cat']
                }
            
            request.session['process_options'] = process_options
            return redirect('step4')
    else:
        form = ProcessingOptionsForm()
    
    return render(request, 'predictor/step3_processing.html', {'form': form})


@login_required
def step4_features(request):
    """Step 4: Feature selection"""
    if 'process_options' not in request.session:
        messages.error(request, 'Please complete processing options first.')
        return redirect('step3')
    
    dataset_id = request.session['dataset_id']
    target_col = request.session['target_col']
    process_options = request.session['process_options']
    
    dataset = DatasetUpload.objects.get(id=dataset_id)
    df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
    
    # Process data to get available features
    processed_df = process_data(df.clone(), target_col, process_options)
    available_features = [col for col in processed_df.columns if col != target_col]
    
    if request.method == 'POST':
        selected_features = request.POST.getlist('features')
        if selected_features:
            request.session['features'] = selected_features
            return redirect('step5')
        else:
            messages.error(request, 'Please select at least one feature.')
    
    return render(request, 'predictor/step4_features.html', {
        'features': available_features,
        'target_col': target_col
    })


@login_required
def step5_models(request):
    """Step 5: Model selection"""
    if 'features' not in request.session:
        messages.error(request, 'Please select features first.')
        return redirect('step4')
    
    available_models = list(MODELS.keys())
    
    if request.method == 'POST':
        selected_models = request.POST.getlist('models')
        if selected_models:
            request.session['selected_models'] = selected_models
            
            # Store hyperparameter tuning preferences
            use_tuning = request.POST.get('use_tuning') == 'true'
            tuning_method = request.POST.get('tuning_method', 'grid')
            request.session['use_tuning'] = use_tuning
            request.session['tuning_method'] = tuning_method
            
            # Store custom parameters for each model
            custom_params = {}
            for model in selected_models:
                param_key = f'params_{model}'
                if param_key in request.POST and request.POST[param_key].strip():
                    try:
                        import json
                        params = json.loads(request.POST[param_key])
                        custom_params[model] = params
                    except json.JSONDecodeError:
                        messages.warning(request, f'Invalid JSON for {model}, using default parameters.')
            
            request.session['custom_params'] = custom_params
            
            return redirect('step6')
        else:
            messages.error(request, 'Please select at least one model.')
    
    return render(request, 'predictor/step5_models.html', {
        'models': available_models
    })


@login_required
def step6_results(request):
    """Step 6: Metric selection and results"""
    if 'selected_models' not in request.session:
        messages.error(request, 'Please select models first.')
        return redirect('step5')
    
    available_metrics = list(METRICS.keys())
    results = None
    
    if request.method == 'POST':
        metric_name = request.POST.get('metric')
        if metric_name:
            # Get all session data
            dataset_id = request.session['dataset_id']
            target_col = request.session['target_col']
            process_options = request.session['process_options']
            features = request.session['features']
            selected_models = request.session['selected_models']
            
            # Store in session for AJAX call
            request.session['metric_name'] = metric_name
            request.session['training_started'] = True
            
            return render(request, 'predictor/step6_results.html', {
                'metrics': available_metrics,
                'training': True,
                'selected_models': selected_models
            })
    
    return render(request, 'predictor/step6_results.html', {
        'metrics': available_metrics,
        'results': results,
        'selected_models': request.session.get('selected_models', []),
        'features': request.session.get('features', []),
        'use_tuning': request.session.get('use_tuning', False),
        'tuning_method': request.session.get('tuning_method', 'grid')
    })


@login_required
def train_models_ajax(request):
    """AJAX endpoint for training models with progress"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Invalid request'}, status=400)
    
    try:
        session_key = request.session.session_key
        
        # Clear previous progress logs
        cache.delete(f'training_progress_{session_key}')
        
        log_training_progress(session_key, '🚀 Starting training pipeline...', 5)
        
        # Get all session data
        dataset_id = request.session['dataset_id']
        target_col = request.session['target_col']
        process_options = request.session['process_options']
        features = request.session['features']
        selected_models = request.session['selected_models']
        metric_name = request.session['metric_name']
        use_tuning = request.session.get('use_tuning', False)
        tuning_method = request.session.get('tuning_method', 'grid')
        custom_params = request.session.get('custom_params', {})
        
        log_training_progress(session_key, f'📊 Loading dataset (ID: {dataset_id})...', 10)
        
        # Load and process data
        dataset = DatasetUpload.objects.get(id=dataset_id)
        df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        
        log_training_progress(session_key, f'🔧 Processing data ({len(df)} rows, {len(df.columns)} columns)...', 15)
        processed_df = process_data(df.clone(), target_col, process_options)
        
        log_training_progress(session_key, f'✅ Data processed. Using {len(features)} features.', 20)
        
        # Prepare data for training
        X = processed_df.select(features).to_numpy()
        y = processed_df.select(target_col).to_numpy().ravel()
        
        # Train models with optional hyperparameter tuning
        results = {}
        best_params_all = {}
        best_estimators = {}
        
        total_models = len(selected_models)
        progress_per_model = 60 / total_models  # 60% of progress for training
        
        if use_tuning:
            log_training_progress(session_key, f'🔬 Hyperparameter tuning enabled ({tuning_method} search)', 25)
            
            # Train with hyperparameter tuning
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            log_training_progress(session_key, f'📏 Train set: {len(X_train)} samples, Test set: {len(X_test)} samples', 30)
            
            # Map metric name to sklearn scoring name
            scoring_map = {
                'accuracy': 'accuracy',
                'precision': 'precision_weighted',
                'recall': 'recall_weighted',
                'f1': 'f1_weighted',
                'roc_auc': 'roc_auc_ovr_weighted'
            }
            scoring = scoring_map.get(metric_name, 'f1_weighted')
            
            for idx, model_name in enumerate(selected_models):
                current_progress = 30 + (idx * progress_per_model)
                log_training_progress(session_key, f'🤖 Training {model_name} ({idx+1}/{total_models})...', current_progress)
                
                best_estimator, best_params = tune_model(
                    model_name, 
                    X_train, 
                    y_train, 
                    method=tuning_method,
                    scoring=scoring
                )
                
                log_training_progress(session_key, f'✨ {model_name} tuning complete. Evaluating...', current_progress + progress_per_model * 0.5)
                
                # Evaluate tuned model
                y_pred = best_estimator.predict(X_test)
                
                metrics = {
                    'accuracy': float(accuracy_score(y_test, y_pred)),
                    'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
                    'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
                    'f1': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
                }
                
                try:
                    if hasattr(best_estimator, 'predict_proba'):
                        y_proba = best_estimator.predict_proba(X_test)
                        metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted'))
                    else:
                        metrics['roc_auc'] = 0.0
                except Exception:
                    metrics['roc_auc'] = 0.0
                
                results[model_name] = metrics
                best_params_all[model_name] = best_params
                best_estimators[model_name] = best_estimator
                
                log_training_progress(session_key, f'✅ {model_name} complete. {metric_name}: {metrics[metric_name]:.4f}', current_progress + progress_per_model)
        else:
            log_training_progress(session_key, f'🤖 Training {total_models} models without hyperparameter tuning...', 30)
            
            # Train without tuning (use original function)
            evaluation = train_and_evaluate(
                processed_df, 
                target_col, 
                features, 
                selected_models, 
                metric_name,
                custom_params=custom_params
            )
            results = evaluation['results']
            best_model = evaluation['best_model']
            best_score = evaluation['best_score']
            
            log_training_progress(session_key, f'✅ All models trained successfully', 85)
        
        # If tuning was used, determine best model from results
        if use_tuning:
            best_model = max(results.items(), key=lambda x: x[1][metric_name])[0]
            best_score = float(results[best_model][metric_name])
            log_training_progress(session_key, f'🏆 Best model: {best_model} ({metric_name}: {best_score:.4f})', 90)
        
        # Save the best model to file
        model_filename = None
        if use_tuning and best_model in best_estimators:
            log_training_progress(session_key, f'💾 Saving {best_model} to disk...', 92)
            
            # Save tuned model with project-based structure
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Determine project folder
            project_id = request.session.get('project_id')
            if project_id:
                model_dir = os.path.join('media', 'projects', f'project_{project_id}', 'models')
            else:
                model_dir = os.path.join('media', 'models', 'standalone')
            
            os.makedirs(model_dir, exist_ok=True)
            
            model_filename = f"model_{best_model}_{timestamp}.pkl"
            model_path = os.path.join(model_dir, model_filename)
            
            with open(model_path, 'wb') as f:
                pickle.dump(best_estimators[best_model], f)
            
            log_training_progress(session_key, f'✅ Model saved: {model_filename}', 95)
        
        log_training_progress(session_key, '📝 Saving experiment to database...', 97)
        
        # Save experiment
        project_id = request.session.get('project_id')
        project = None
        if project_id:
            try:
                project = Project.objects.get(id=project_id, user=request.user)
            except Project.DoesNotExist:
                pass
        
        experiment = MLExperiment.objects.create(
            project=project,
            dataset=dataset,
            target_column=target_col,
            features=features,
            processing_options=process_options,
            selected_models=selected_models,
            metric_name=metric_name,
            results=results,
            best_model=best_model,
            best_score=best_score,
            hyperparameter_tuning=use_tuning,
            tuning_method=tuning_method if use_tuning else None,
            best_params=best_params_all if use_tuning else {},
            custom_params=custom_params,
            model_file=model_filename,
            user=request.user,
            session_key=request.session.session_key
        )
        
        log_training_progress(session_key, '🎉 Training complete! All results saved.', 100)
        
        # Format results for frontend - extract the chosen metric score
        formatted_results = {}
        if use_tuning:
            for model_name, metrics_dict in results.items():
                formatted_results[model_name] = metrics_dict[metric_name]
        else:
            formatted_results = results
        
        return JsonResponse({
            'success': True,
            'results': formatted_results,
            'best_model': best_model,
            'best_score': best_score,
            'best_params': best_params_all if use_tuning else {},
            'experiment_id': experiment.id
        })
        
    except Exception as e:
        log_training_progress(request.session.session_key, f'❌ Error: {str(e)}', 0)
        return JsonResponse({'error': str(e)}, status=500)


@login_required
def download_model(request, experiment_id):
    """Download saved model file in different formats"""
    try:
        experiment = MLExperiment.objects.get(id=experiment_id, user=request.user)
        
        if not experiment.model_saved or not experiment.model_file:
            messages.error(request, 'Model not saved for this experiment.')
            return redirect('profile')
        
        # Get format from query parameters (default: pkl)
        format_type = request.GET.get('format', 'pkl')
        
        from django.http import FileResponse, HttpResponse
        import joblib
        import tempfile
        import io
        
        # Load the model from the saved file
        model_path = experiment.model_file.path
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Prepare metadata
        metadata = {
            'experiment_id': experiment.id,
            'best_model': experiment.best_model,
            'best_score': float(experiment.best_score) if experiment.best_score else None,
            'metric': experiment.metric_name,
            'features': experiment.features,
            'target_column': experiment.target_column,
            'processing_options': experiment.processing_options,
            'created_at': experiment.created_at.isoformat(),
            'results': experiment.results,
            'best_params': experiment.best_params if experiment.hyperparameter_tuning else None,
            'hyperparameter_tuning': experiment.hyperparameter_tuning,
            'tuning_method': experiment.tuning_method if experiment.hyperparameter_tuning else None,
            'custom_params': experiment.custom_params,
        }
        
        # Create bundle with model and metadata
        bundle = {
            'model': model,
            'metadata': metadata
        }
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if format_type == 'json':
            # Export metadata only as JSON (for inspection)
            response = HttpResponse(json.dumps(metadata, indent=2), content_type='application/json')
            response['Content-Disposition'] = f'attachment; filename="{experiment.best_model}_metadata_{timestamp}.json"'
            return response
        
        elif format_type == 'joblib':
            # Save as joblib format using BytesIO
            buffer = io.BytesIO()
            joblib.dump(bundle, buffer, compress=3)
            buffer.seek(0)
            
            response = FileResponse(
                buffer, 
                as_attachment=True, 
                filename=f'{experiment.best_model}_{timestamp}.joblib'
            )
            response['Content-Type'] = 'application/octet-stream'
            return response
            
        elif format_type == 'pickle':
            # Save as .pickle format using BytesIO
            buffer = io.BytesIO()
            pickle.dump(bundle, buffer)
            buffer.seek(0)
            
            response = FileResponse(
                buffer, 
                as_attachment=True, 
                filename=f'{experiment.best_model}_{timestamp}.pickle'
            )
            response['Content-Type'] = 'application/octet-stream'
            return response
        
        else:  # Default: pkl format
            # Save as .pkl format using BytesIO
            buffer = io.BytesIO()
            pickle.dump(bundle, buffer)
            buffer.seek(0)
            
            response = FileResponse(
                buffer, 
                as_attachment=True, 
                filename=f'{experiment.best_model}_{timestamp}.pkl'
            )
            response['Content-Type'] = 'application/octet-stream'
            return response
    
    except MLExperiment.DoesNotExist:
        messages.error(request, 'Experiment not found.')
        return redirect('profile')
    except Exception as e:
        messages.error(request, f'Error downloading model: {str(e)}')
        return redirect('profile')


@login_required
def save_model(request, experiment_id):
    """Save trained model for an experiment"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Invalid request'}, status=400)
    
    try:
        experiment = MLExperiment.objects.get(id=experiment_id, user=request.user)
        
        # Reload data and retrain best model
        dataset = experiment.dataset
        
        # Check if dataset file exists
        if not dataset.file or not os.path.exists(dataset.file.path):
            return JsonResponse({
                'error': 'Dataset file not found. The original dataset may have been deleted.'
            }, status=404)
        
        df = pl.read_csv(dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        processed_df = process_data(df.clone(), experiment.target_column, experiment.processing_options)
        
        X = processed_df.select(experiment.features).to_numpy()
        y = processed_df.select(experiment.target_column).to_numpy().ravel()
        
        # Get model class and train
        from .ml_utils import MODELS
        model_class = MODELS[experiment.best_model]
        model = model_class()
        
        # Apply best params if available
        if experiment.best_params and experiment.best_model in experiment.best_params:
            model.set_params(**experiment.best_params[experiment.best_model])
        
        model.fit(X, y)
        
        # Save model to file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_filename = f'model_exp_{experiment_id}_{timestamp}.pkl'
        
        # Use BytesIO to save directly without creating files manually
        from io import BytesIO
        from django.core.files import File
        buffer = BytesIO()
        pickle.dump(model, buffer)
        buffer.seek(0)
        
        # Save using Django's FileField - it will handle the path automatically
        experiment.model_file.save(model_filename, File(buffer), save=True)
        experiment.model_saved = True
        
        return JsonResponse({'success': True, 'message': 'Model saved successfully'})
    
    except MLExperiment.DoesNotExist:
        return JsonResponse({'error': 'Experiment not found'}, status=404)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({'error': str(e)}, status=500)


@login_required
def reset_session(request):
    """Reset session and start over"""
    request.session.flush()
    messages.info(request, 'Session reset. Starting fresh!')
    return redirect('step1')


@login_required
def pretrained_models_list(request):
    """List all pretrained models for the user"""
    models = PretrainedModel.objects.filter(user=request.user, is_active=True)
    return render(request, 'predictor/pretrained_models.html', {'models': models})


@login_required
def upload_pretrained_model(request):
    """Upload a pretrained model"""
    if request.method == 'POST':
        form = PretrainedModelUploadForm(request.POST, request.FILES)
        if form.is_valid():
            pretrained_model = form.save(commit=False)
            pretrained_model.user = request.user
            pretrained_model.save()
            messages.success(request, f'Model "{pretrained_model.name}" uploaded successfully!')
            return redirect('pretrained_models')
    else:
        form = PretrainedModelUploadForm()
    
    return render(request, 'predictor/upload_pretrained.html', {'form': form})


@login_required
def delete_pretrained_model(request, model_id):
    """Delete a pretrained model"""
    try:
        pretrained_model = PretrainedModel.objects.get(id=model_id, user=request.user)
        pretrained_model.is_active = False
        pretrained_model.save()
        messages.success(request, f'Model "{pretrained_model.name}" deleted successfully!')
    except PretrainedModel.DoesNotExist:
        messages.error(request, 'Model not found.')
    
    return redirect('pretrained_models')


@login_required
def make_prediction(request, model_id):
    """Make predictions using a pretrained model"""
    try:
        pretrained_model = PretrainedModel.objects.get(id=model_id, user=request.user, is_active=True)
    except PretrainedModel.DoesNotExist:
        messages.error(request, 'Model not found.')
        return redirect('pretrained_models')
    
    prediction_result = None
    
    if request.method == 'POST':
        form = PredictionInputForm(request.POST, features=pretrained_model.features)
        if form.is_valid():
            try:
                # Load the model
                with pretrained_model.model_file.open('rb') as f:
                    model = pickle.load(f)
                
                # Prepare input data
                input_data = {}
                feature_values = []
                for feature in pretrained_model.features:
                    value = form.cleaned_data[feature]
                    input_data[feature] = value
                    # Try to convert to float
                    try:
                        feature_values.append(float(value))
                    except ValueError:
                        feature_values.append(value)
                
                # Make prediction
                input_array = np.array([feature_values])
                prediction = model.predict(input_array)
                
                # Try to get probability if available
                try:
                    prediction_proba = model.predict_proba(input_array)
                    prediction_result = {
                        'prediction': prediction.tolist(),
                        'probability': prediction_proba.tolist()
                    }
                except:
                    prediction_result = {
                        'prediction': prediction.tolist()
                    }
                
                # Save prediction to database
                Prediction.objects.create(
                    pretrained_model=pretrained_model,
                    input_data=input_data,
                    prediction=prediction_result,
                    user=request.user
                )
                
                messages.success(request, 'Prediction completed successfully!')
                
            except Exception as e:
                messages.error(request, f'Error making prediction: {str(e)}')
    else:
        form = PredictionInputForm(features=pretrained_model.features)
    
    return render(request, 'predictor/make_prediction.html', {
        'form': form,
        'model': pretrained_model,
        'prediction_result': prediction_result
    })


@login_required
def prediction_history(request, model_id):
    """View prediction history for a pretrained model"""
    try:
        pretrained_model = PretrainedModel.objects.get(id=model_id, user=request.user, is_active=True)
        predictions = Prediction.objects.filter(pretrained_model=pretrained_model, user=request.user)
        
        return render(request, 'predictor/prediction_history.html', {
            'model': pretrained_model,
            'predictions': predictions
        })
    except PretrainedModel.DoesNotExist:
        messages.error(request, 'Model not found.')
        return redirect('pretrained_models')


@login_required
def compare_experiments(request):
    """Compare multiple experiments side-by-side"""
    experiments = MLExperiment.objects.filter(user=request.user).order_by('-created_at')
    
    if request.method == 'POST':
        experiment_ids = request.POST.getlist('experiment_ids')
        if len(experiment_ids) >= 2:
            selected_experiments = MLExperiment.objects.filter(
                id__in=experiment_ids, 
                user=request.user
            )
            
            # Prepare comparison data
            comparison_data = []
            for exp in selected_experiments:
                comparison_data.append({
                    'id': exp.id,
                    'dataset': exp.dataset.filename,
                    'target': exp.target_column,
                    'features_count': len(exp.features),
                    'models': exp.selected_models,
                    'best_model': exp.best_model,
                    'best_score': exp.best_score,
                    'metric': exp.metric_name,
                    'results': exp.results,
                    'hyperparameter_tuning': exp.hyperparameter_tuning,
                    'tuning_method': exp.tuning_method,
                    'created_at': exp.created_at,
                })
            
            return render(request, 'predictor/compare_experiments.html', {
                'experiments': experiments,
                'comparison_data': comparison_data
            })
        else:
            messages.error(request, 'Please select at least 2 experiments to compare.')
    
    return render(request, 'predictor/compare_experiments.html', {
        'experiments': experiments
    })


@login_required
def analytics_dashboard(request):
    """Enhanced analytics dashboard with charts"""
    user_experiments = MLExperiment.objects.filter(user=request.user).order_by('-created_at')
    
    # Calculate statistics
    total_experiments = user_experiments.count()
    avg_score = user_experiments.aggregate(avg_score=models.Avg('best_score'))['avg_score'] or 0
    
    # Model performance over time
    experiments_data = []
    for exp in user_experiments[:20]:  # Last 20 experiments
        experiments_data.append({
            'id': exp.id,
            'date': exp.created_at.strftime('%Y-%m-%d'),
            'score': float(exp.best_score),
            'model': exp.best_model,
            'metric': exp.metric_name,
            'dataset': exp.dataset.filename,
        })
    
    # Most used models
    model_usage = {}
    for exp in user_experiments:
        for model in exp.selected_models:
            model_usage[model] = model_usage.get(model, 0) + 1
    
    return render(request, 'predictor/analytics_dashboard.html', {
        'total_experiments': total_experiments,
        'avg_score': avg_score,
        'experiments_data': experiments_data,
        'model_usage': model_usage,
        'recent_experiments': user_experiments[:10]
    })


@login_required
def export_experiment(request, experiment_id):
    """Export experiment results as JSON/CSV"""
    try:
        experiment = MLExperiment.objects.get(id=experiment_id, user=request.user)
        
        export_format = request.GET.get('format', 'json')
        
        if export_format == 'json':
            import json
            from django.http import HttpResponse
            
            data = {
                'experiment_id': experiment.id,
                'dataset': experiment.dataset.filename,
                'target_column': experiment.target_column,
                'features': experiment.features,
                'selected_models': experiment.selected_models,
                'metric_name': experiment.metric_name,
                'results': experiment.results,
                'best_model': experiment.best_model,
                'best_score': float(experiment.best_score),
                'hyperparameter_tuning': experiment.hyperparameter_tuning,
                'tuning_method': experiment.tuning_method,
                'best_params': experiment.best_params,
                'created_at': experiment.created_at.isoformat(),
            }
            
            response = HttpResponse(
                json.dumps(data, indent=2),
                content_type='application/json'
            )
            response['Content-Disposition'] = f'attachment; filename="experiment_{experiment.id}.json"'
            return response
        
        elif export_format == 'csv':
            import csv
            from django.http import HttpResponse
            
            response = HttpResponse(content_type='text/csv')
            response['Content-Disposition'] = f'attachment; filename="experiment_{experiment.id}.csv"'
            
            writer = csv.writer(response)
            writer.writerow(['Model', 'Score'])
            
            for model_name, score in experiment.results.items():
                # Handle both dict and direct score values
                if isinstance(score, dict):
                    # If it's a dict, extract the metric used
                    score_value = score.get(experiment.metric_name, 'N/A')
                else:
                    # If it's a direct value (float/int), use it
                    score_value = score
                
                writer.writerow([model_name, score_value])
            
            return response
        
    except MLExperiment.DoesNotExist:
        messages.error(request, 'Experiment not found.')
        return redirect('profile')


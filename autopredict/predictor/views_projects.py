# Project and Dashboard Management Views
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.db.models import Count, Avg, Q
import polars as pl
import json

from .models import Project, MLExperiment, Dashboard, DashboardWidget, DatasetUpload
from .forms import ProjectForm, DashboardForm, DashboardWidgetForm


# ==================== PROJECT VIEWS ====================

@login_required
def projects_list(request):
    """List all projects for the current user"""
    projects = Project.objects.filter(user=request.user)
    
    context = {
        'projects': projects
    }
    return render(request, 'predictor/projects_list.html', context)


@login_required
def project_create(request):
    """Create a new project"""
    if request.method == 'POST':
        form = ProjectForm(request.POST)
        if form.is_valid():
            project = form.save(commit=False)
            project.user = request.user
            project.save()
            messages.success(request, f'Project "{project.name}" created successfully!')
            return redirect('project_detail', project_id=project.id)
    else:
        form = ProjectForm()
    
    return render(request, 'predictor/project_form.html', {'form': form, 'action': 'Create'})


@login_required
def project_detail(request, project_id):
    """View project details and experiments"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    experiments = project.experiments.all().order_by('-created_at')
    dashboards = project.dashboards.all().order_by('-created_at')
    datasets = project.datasets.all().order_by('-uploaded_at')
    
    # Calculate statistics
    avg_score = experiments.filter(best_score__isnull=False).aggregate(Avg('best_score'))['best_score__avg']
    best_experiment = experiments.filter(best_score__isnull=False).order_by('-best_score').first()
    best_model = best_experiment.best_model if best_experiment else None
    
    context = {
        'project': project,
        'experiments': experiments,
        'dashboards': dashboards,
        'datasets': datasets,
        'avg_score': avg_score,
        'best_model': best_model,
    }
    return render(request, 'predictor/project_detail.html', context)


@login_required
def project_edit(request, project_id):
    """Edit an existing project"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    
    if request.method == 'POST':
        form = ProjectForm(request.POST, instance=project)
        if form.is_valid():
            form.save()
            messages.success(request, f'Project "{project.name}" updated successfully!')
            return redirect('project_detail', project_id=project.id)
    else:
        form = ProjectForm(instance=project)
    
    return render(request, 'predictor/project_form.html', {
        'form': form, 
        'action': 'Edit',
        'project': project
    })


@login_required
def project_delete(request, project_id):
    """Delete a project"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    
    if request.method == 'POST':
        project_name = project.name
        project.delete()
        messages.success(request, f'Project "{project_name}" deleted successfully!')
        return redirect('projects_list')
    
    return render(request, 'predictor/project_confirm_delete.html', {'project': project})


@login_required
def project_compare(request, project_id):
    """Compare experiments within a project"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    experiments = project.experiments.filter(best_score__isnull=False).order_by('-best_score')
    
    context = {
        'project': project,
        'experiments': experiments
    }
    return render(request, 'predictor/project_compare.html', context)


@login_required
def project_upload_dataset(request, project_id):
    """Upload a dataset to a project"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    
    if request.method == 'POST':
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        file = request.FILES.get('file')
        
        if file and name:
            dataset = DatasetUpload.objects.create(
                user=request.user,
                project=project,
                name=name,
                description=description,
                file=file
            )
            messages.success(request, f'Dataset "{name}" uploaded successfully!')
        else:
            messages.error(request, 'Please provide a name and file.')
    
    return redirect('project_detail', project_id=project.id)


# ==================== DASHBOARD VIEWS ====================

@login_required
def dashboards_list(request):
    """List all dashboards for the current user"""
    dashboards = Dashboard.objects.filter(user=request.user).select_related('dataset')
    
    context = {
        'dashboards': dashboards
    }
    return render(request, 'predictor/dashboards_list.html', context)


@login_required
def dashboard_create(request):
    """Create a new dashboard"""
    if request.method == 'POST':
        form = DashboardForm(request.POST, user=request.user)
        if form.is_valid():
            dashboard = form.save(commit=False)
            dashboard.user = request.user
            dashboard.save()
            messages.success(request, f'Dashboard "{dashboard.name}" created successfully!')
            return redirect('dashboard_builder', dashboard_id=dashboard.id)
    else:
        # Filter datasets for current user
        form = DashboardForm(user=request.user)
        form.fields['dataset'].queryset = DatasetUpload.objects.filter(
            Q(session_key=request.session.session_key) | Q(mlexperiment__user=request.user)
        ).distinct()
        
        # Pre-select project if provided in URL
        if request.GET.get('project'):
            form.initial['project'] = request.GET.get('project')
    
    return render(request, 'predictor/dashboard_form.html', {'form': form, 'action': 'Create'})


@login_required
def dashboard_view(request, dashboard_id):
    """View a dashboard"""
    dashboard = get_object_or_404(Dashboard, id=dashboard_id)
    
    # Check permissions
    if not dashboard.is_public and dashboard.user != request.user:
        messages.error(request, 'You do not have permission to view this dashboard.')
        return redirect('dashboards_list')
    
    # Get drill-through filters from query parameters
    filter_column = request.GET.get('filter_column')
    filter_value = request.GET.get('filter_value')
    source_dashboard_id = request.GET.get('source')
    current_page = request.GET.get('page', 'Page 1')
    
    # Get all pages
    all_widgets = dashboard.widgets.all()
    pages = sorted(set(w.page for w in all_widgets))
    if not pages:
        pages = ['Page 1']
    
    # Get widgets for current page
    widgets = all_widgets.filter(page=current_page).order_by('position')
    
    # Serialize widgets for JavaScript with drill-through config
    widgets_data = [{
        'id': w.id,
        'chart_type': w.chart_type,
        'x_column': w.x_column or '',
        'y_column': w.y_column or '',
        'color_column': w.color_column or '',
        'aggregation': w.aggregation,
        'enable_drillthrough': w.enable_drillthrough,
        'drillthrough_dashboard_id': w.drillthrough_dashboard.id if w.drillthrough_dashboard else None,
        'drillthrough_column': w.drillthrough_column or '',
        'drillthrough_page': w.drillthrough_page or ''
    } for w in widgets]
    
    # Load dataset for rendering charts
    try:
        df = pl.read_csv(dashboard.dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        
        # Apply drill-through filter if present
        if filter_column and filter_value and filter_column in df.columns:
            # Convert filter value to appropriate type
            col_dtype = df[filter_column].dtype
            if col_dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64]:
                try:
                    filter_value = int(filter_value)
                except:
                    pass
            elif col_dtype in [pl.Float32, pl.Float64]:
                try:
                    filter_value = float(filter_value)
                except:
                    pass
            
            df = df.filter(pl.col(filter_column) == filter_value)
        
        dataset_info = {
            'columns': df.columns,
            'rows': len(df),
            'data': df.to_dicts()[:1000]  # Limit to 1000 rows for performance
        }
    except Exception as e:
        dataset_info = None
        messages.warning(request, f'Could not load dataset: {str(e)}')
    
    # Get source dashboard for breadcrumb
    source_dashboard = None
    if source_dashboard_id:
        try:
            source_dashboard = Dashboard.objects.get(id=source_dashboard_id)
        except Dashboard.DoesNotExist:
            pass
    
    context = {
        'dashboard': dashboard,
        'widgets': widgets,
        'widgets_data': json.dumps(widgets_data),
        'dataset_info': json.dumps(dataset_info) if dataset_info else None,
        'filter_column': filter_column,
        'filter_value': filter_value,
        'source_dashboard': source_dashboard,
        'pages': pages,
        'current_page': current_page
    }
    return render(request, 'predictor/dashboard_view.html', context)


@login_required
def dashboard_builder(request, dashboard_id):
    """Dashboard builder interface"""
    dashboard = get_object_or_404(Dashboard, id=dashboard_id, user=request.user)
    
    # Get current page from query parameter
    current_page = request.GET.get('page', 'Page 1')
    
    # Get all pages
    all_widgets = dashboard.widgets.all()
    pages = sorted(set(w.page for w in all_widgets))
    if not pages:
        pages = ['Page 1']
    
    # Get widgets for current page
    widgets = all_widgets.filter(page=current_page).order_by('position')
    
    # Serialize widgets for JavaScript
    widgets_data = [{
        'id': w.id,
        'chart_type': w.chart_type,
        'x_column': w.x_column or '',
        'y_column': w.y_column or '',
        'color_column': w.color_column or '',
        'aggregation': w.aggregation,
        'width': w.width,
        'height': w.height
    } for w in widgets]
    
    # Load dataset columns and data
    try:
        df = pl.read_csv(dashboard.dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        columns = df.columns
        numeric_columns = [col for col in columns if df[col].dtype in [pl.Int64, pl.Float64]]
        categorical_columns = [col for col in columns if df[col].dtype in [pl.Utf8, pl.Categorical]]
        dataset_info = {
            'columns': columns,
            'rows': len(df),
            'data': df.to_dicts()[:1000]  # Limit to 1000 rows for performance
        }
    except Exception as e:
        messages.error(request, f'Could not load dataset: {str(e)}')
        return redirect('dashboards_list')
    
    context = {
        'dashboard': dashboard,
        'widgets': widgets,
        'widgets_data': json.dumps(widgets_data),
        'dataset_info': json.dumps(dataset_info),
        'columns': columns,
        'numeric_columns': numeric_columns,
        'categorical_columns': categorical_columns,
        'pages': pages,
        'current_page': current_page
    }
    return render(request, 'predictor/dashboard_builder.html', context)


@login_required
def dashboard_edit(request, dashboard_id):
    """Edit dashboard settings"""
    dashboard = get_object_or_404(Dashboard, id=dashboard_id, user=request.user)
    
    if request.method == 'POST':
        form = DashboardForm(request.POST, instance=dashboard, user=request.user)
        if form.is_valid():
            form.save()
            messages.success(request, f'Dashboard "{dashboard.name}" updated successfully!')
            return redirect('dashboard_view', dashboard_id=dashboard.id)
    else:
        form = DashboardForm(instance=dashboard, user=request.user)
        form.fields['dataset'].queryset = DatasetUpload.objects.filter(
            Q(session_key=request.session.session_key) | Q(mlexperiment__user=request.user)
        ).distinct()
    
    return render(request, 'predictor/dashboard_form.html', {
        'form': form,
        'action': 'Edit',
        'dashboard': dashboard
    })


@login_required
def dashboard_delete(request, dashboard_id):
    """Delete a dashboard"""
    dashboard = get_object_or_404(Dashboard, id=dashboard_id, user=request.user)
    
    if request.method == 'POST':
        dashboard_name = dashboard.name
        dashboard.delete()
        messages.success(request, f'Dashboard "{dashboard_name}" deleted successfully!')
        return redirect('dashboards_list')
    
    return render(request, 'predictor/dashboard_confirm_delete.html', {'dashboard': dashboard})


@login_required
def widget_add(request, dashboard_id):
    """Add a widget to dashboard"""
    dashboard = get_object_or_404(Dashboard, id=dashboard_id, user=request.user)
    
    # Load dataset columns
    try:
        df = pl.read_csv(dashboard.dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        columns = df.columns
    except Exception as e:
        messages.error(request, f'Could not load dataset: {str(e)}')
        return redirect('dashboard_builder', dashboard_id=dashboard.id)
    
    if request.method == 'POST':
        form = DashboardWidgetForm(request.POST, dataset_columns=columns, user=request.user, dashboard=dashboard)
        if form.is_valid():
            widget = form.save(commit=False)
            widget.dashboard = dashboard
            widget.position = dashboard.widgets.count()
            widget.save()
            messages.success(request, 'Widget added successfully!')
            return redirect('dashboard_builder', dashboard_id=dashboard.id)
    else:
        form = DashboardWidgetForm(dataset_columns=columns, user=request.user, dashboard=dashboard)
        
        # Pre-populate form from query parameters
        if request.GET.get('chart_type'):
            form.initial['chart_type'] = request.GET.get('chart_type')
        if request.GET.get('x_column'):
            form.initial['x_column'] = request.GET.get('x_column')
        if request.GET.get('y_column'):
            form.initial['y_column'] = request.GET.get('y_column')
        if request.GET.get('aggregation'):
            form.initial['aggregation'] = request.GET.get('aggregation')
    
    return render(request, 'predictor/widget_form.html', {
        'form': form,
        'dashboard': dashboard,
        'action': 'Add'
    })


@login_required
def widget_edit(request, widget_id):
    """Edit a dashboard widget"""
    widget = get_object_or_404(DashboardWidget, id=widget_id, dashboard__user=request.user)
    dashboard = widget.dashboard
    
    # Load dataset columns
    try:
        df = pl.read_csv(dashboard.dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        columns = df.columns
    except Exception as e:
        messages.error(request, f'Could not load dataset: {str(e)}')
        return redirect('dashboard_builder', dashboard_id=dashboard.id)
    
    if request.method == 'POST':
        form = DashboardWidgetForm(request.POST, instance=widget, dataset_columns=columns, user=request.user, dashboard=dashboard)
        if form.is_valid():
            form.save()
            messages.success(request, 'Widget updated successfully!')
            return redirect('dashboard_builder', dashboard_id=dashboard.id)
    else:
        form = DashboardWidgetForm(instance=widget, dataset_columns=columns, user=request.user, dashboard=dashboard)
    
    return render(request, 'predictor/widget_form.html', {
        'form': form,
        'dashboard': dashboard,
        'widget': widget,
        'action': 'Edit'
    })


@login_required
def widget_delete(request, widget_id):
    """Delete a dashboard widget"""
    widget = get_object_or_404(DashboardWidget, id=widget_id, dashboard__user=request.user)
    dashboard_id = widget.dashboard.id
    
    if request.method == 'POST':
        widget.delete()
        messages.success(request, 'Widget deleted successfully!')
        return JsonResponse({'success': True})
    
    return JsonResponse({'error': 'Invalid request'}, status=400)


@login_required
def widget_update_layout(request, widget_id):
    """Update widget layout (position, width, height)"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Invalid request'}, status=400)
    
    widget = get_object_or_404(DashboardWidget, id=widget_id, dashboard__user=request.user)
    
    try:
        data = json.loads(request.body)
        if 'width' in data:
            widget.width = int(data['width'])
        if 'height' in data:
            widget.height = int(data['height'])
        if 'position' in data:
            widget.position = int(data['position'])
        widget.save()
        return JsonResponse({'success': True})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)


@login_required
def widget_data_api(request, widget_id):
    """API endpoint to get widget data"""
    widget = get_object_or_404(DashboardWidget, id=widget_id)
    dashboard = widget.dashboard
    
    # Check permissions
    if not dashboard.is_public and dashboard.user != request.user:
        return JsonResponse({'error': 'Permission denied'}, status=403)
    
    try:
        df = pl.read_csv(dashboard.dataset.file.path, null_values=['NA', 'N/A', 'null', 'NULL', ''])
        
        # Apply filters if any
        if widget.filters:
            for column, filter_value in widget.filters.items():
                if column in df.columns:
                    df = df.filter(pl.col(column) == filter_value)
        
        # Prepare data based on chart type
        if widget.chart_type == 'table':
            data = df.to_dicts()[:100]  # Limit rows
        elif widget.chart_type == 'metric':
            # Single metric value
            if widget.aggregation and widget.y_column:
                if widget.aggregation == 'count':
                    value = len(df)
                elif widget.aggregation == 'sum':
                    value = df[widget.y_column].sum()
                elif widget.aggregation == 'avg':
                    value = df[widget.y_column].mean()
                elif widget.aggregation == 'min':
                    value = df[widget.y_column].min()
                elif widget.aggregation == 'max':
                    value = df[widget.y_column].max()
                else:
                    value = len(df)
                data = {'value': value}
            else:
                data = {'value': len(df)}
        else:
            # Chart data
            if widget.x_column and widget.y_column:
                if widget.aggregation:
                    # Aggregated data
                    if widget.aggregation == 'count':
                        result = df.group_by(widget.x_column).agg(pl.count().alias(widget.y_column))
                    elif widget.aggregation == 'sum':
                        result = df.group_by(widget.x_column).agg(pl.col(widget.y_column).sum())
                    elif widget.aggregation == 'avg':
                        result = df.group_by(widget.x_column).agg(pl.col(widget.y_column).mean())
                    elif widget.aggregation == 'min':
                        result = df.group_by(widget.x_column).agg(pl.col(widget.y_column).min())
                    elif widget.aggregation == 'max':
                        result = df.group_by(widget.x_column).agg(pl.col(widget.y_column).max())
                    else:
                        result = df.select([widget.x_column, widget.y_column])
                    
                    data = result.to_dicts()
                else:
                    # Raw data (limit for performance)
                    columns_to_select = [widget.x_column, widget.y_column]
                    if widget.color_column and widget.color_column in df.columns:
                        columns_to_select.append(widget.color_column)
                    
                    data = df.select(columns_to_select).to_dicts()[:1000]
            else:
                data = []
        
        return JsonResponse({
            'success': True,
            'data': data,
            'widget': {
                'title': widget.title,
                'chart_type': widget.chart_type,
                'x_column': widget.x_column,
                'y_column': widget.y_column,
                'color_column': widget.color_column,
            }
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@login_required
def project_datasets_api(request, project_id):
    """API endpoint to get datasets for a project"""
    try:
        project = get_object_or_404(Project, id=project_id, user=request.user)
        datasets = project.datasets.all().order_by('-uploaded_at')
        
        datasets_data = []
        for dataset in datasets:
            datasets_data.append({
                'id': dataset.id,
                'name': dataset.name,
                'display_name': dataset.display_name,
                'description': dataset.description,
                'filename': dataset.filename,
                'size': f"{dataset.file.size // 1024} KB" if dataset.file else "N/A",
                'uploaded_at': dataset.uploaded_at.strftime('%b %d, %Y %I:%M %p')
            })
        
        return JsonResponse({
            'success': True,
            'datasets': datasets_data
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def serve_media_file(request, filename):
    """Serve static media files like example scripts"""
    from django.conf import settings
    from django.http import FileResponse, Http404
    import os
    
    # Security: only allow specific files
    allowed_files = ['model_usage_example.py']
    
    if filename not in allowed_files:
        raise Http404("File not found")
    
    file_path = os.path.join(settings.MEDIA_ROOT, filename)
    
    if not os.path.exists(file_path):
        raise Http404("File not found")
    
    return FileResponse(open(file_path, 'rb'), as_attachment=True, filename=filename)


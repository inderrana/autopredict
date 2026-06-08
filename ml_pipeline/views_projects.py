from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db.models import Count, Q
from .models import Project, MLExperiment, Dataset, SavedModel


@login_required
def home_view(request):
    """Minimal home dashboard with KPIs and recent projects"""
    projects = Project.objects.filter(user=request.user).annotate(
        experiment_count=Count('experiments')
    ).order_by('-updated_at')[:8]

    total_projects  = Project.objects.filter(user=request.user).count()
    total_experiments = MLExperiment.objects.filter(project__user=request.user).count()
    total_saved_models = SavedModel.objects.filter(user=request.user).count()
    total_datasets  = Dataset.objects.filter(user=request.user).count()

    recent_experiments = (
        MLExperiment.objects
        .filter(project__user=request.user, best_model__isnull=False)
        .exclude(best_model='')
        .select_related('project')
        .order_by('-updated_at')[:5]
    )

    return render(request, 'ml_pipeline/home.html', {
        'projects': projects,
        'total_projects': total_projects,
        'total_experiments': total_experiments,
        'total_saved_models': total_saved_models,
        'total_datasets': total_datasets,
        'recent_experiments': recent_experiments,
    })


@login_required
def project_list(request):
    """List all projects for the current user"""
    projects = Project.objects.filter(user=request.user).annotate(
        experiment_count=Count('experiments')
    )
    return render(request, 'ml_pipeline/projects.html', {'projects': projects})


@login_required
def project_create(request):
    """Create a new project"""
    if request.method == 'POST':
        name = request.POST.get('name', '').strip()
        description = request.POST.get('description', '')
        if name:
            project = Project.objects.create(user=request.user, name=name, description=description)
            messages.success(request, f'Project "{name}" created successfully!')
            return redirect('project_detail', project_id=project.id)
        messages.error(request, 'Project name is required.')
    return render(request, 'ml_pipeline/project_create.html')


@login_required
def project_detail(request, project_id):
    """View project details and experiments"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    experiments = project.experiments.select_related('dataset').order_by('-created_at')

    total = experiments.count()
    completed = experiments.filter(
        current_step__gte=7, results__isnull=False
    ).exclude(results={}).count()
    # Also count legacy completed (step=6 with results - before the 7-step update)
    completed += experiments.filter(
        current_step=6
    ).exclude(results={}).count()
    datasets_used = experiments.exclude(dataset__isnull=True).values('dataset').distinct().count()

    context = {
        'project': project,
        'experiments': experiments,
        'total': total,
        'completed': completed,
        'datasets_used': datasets_used,
    }
    return render(request, 'ml_pipeline/project_detail.html', context)


@login_required
def project_delete(request, project_id):
    """Delete a project"""
    project = get_object_or_404(Project, id=project_id, user=request.user)
    if request.method == 'POST':
        name = project.name
        project.delete()
        messages.success(request, f'Project "{name}" deleted successfully!')
        return redirect('project_list')
    return render(request, 'ml_pipeline/project_confirm_delete.html', {'project': project})


@login_required
def new_experiment(request, project_id=None):
    """Clear current session experiment and start a fresh one, optionally linked to a project"""
    if 'experiment_id' in request.session:
        del request.session['experiment_id']
    if project_id:
        return redirect(f'/pipeline/?project_id={project_id}')
    return redirect('pipeline_spa')

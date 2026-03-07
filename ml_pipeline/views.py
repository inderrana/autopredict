from django.shortcuts import redirect
from django.contrib.auth.decorators import login_required
from .models import MLExperiment


@login_required
def home(request):
    """Home page - redirect to SPA"""
    return redirect('pipeline_spa')


@login_required
def reset_pipeline(request):
    """Reset the pipeline and start over (without logging out)"""
    experiment_id = request.session.get('experiment_id')
    if experiment_id:
        try:
            MLExperiment.objects.filter(id=experiment_id).delete()
        except Exception:
            pass
    if 'experiment_id' in request.session:
        del request.session['experiment_id']
    return redirect('pipeline_spa')

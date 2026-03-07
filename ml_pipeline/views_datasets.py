import pandas as pd
from django.shortcuts import redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from .models import Dataset


@login_required
def dataset_list(request):
    """Return JSON list of current user's saved datasets."""
    datasets = Dataset.objects.filter(user=request.user).values(
        'id', 'name', 'row_count', 'column_count', 'columns_info', 'created_at'
    )
    return JsonResponse({'datasets': list(datasets)})


@login_required
@require_POST
def dataset_upload(request):
    """Upload a new dataset and save it to the Dataset library."""
    csv_file = request.FILES.get('csv_file')
    name = request.POST.get('name', '').strip()

    if not csv_file:
        return JsonResponse({'error': 'No file provided.'}, status=400)
    if not name:
        name = csv_file.name  # fall back to filename

    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        return JsonResponse({'error': f'Could not parse CSV: {e}'}, status=400)

    # Reset file pointer so Django can save it
    csv_file.seek(0)

    dataset = Dataset.objects.create(
        user=request.user,
        name=name,
        csv_file=csv_file,
        row_count=len(df),
        column_count=len(df.columns),
        columns_info=df.columns.tolist(),
    )
    return JsonResponse({
        'id': dataset.id,
        'name': dataset.name,
        'row_count': dataset.row_count,
        'column_count': dataset.column_count,
        'columns_info': dataset.columns_info,
    }, status=201)


@login_required
@require_POST
def dataset_delete(request, dataset_id):
    """Delete a dataset owned by the current user."""
    dataset = get_object_or_404(Dataset, id=dataset_id, user=request.user)
    # Don't delete the file if experiments still reference it
    if dataset.experiments.exists():
        return JsonResponse(
            {'error': 'Cannot delete: experiments are using this dataset.'},
            status=400
        )
    dataset.csv_file.delete(save=False)
    dataset.delete()
    return JsonResponse({'ok': True})

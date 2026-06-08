from django.db import models
from django.contrib.auth.models import User
from django.core.files.storage import FileSystemStorage
import json


class Dataset(models.Model):
    """Reusable uploaded CSV datasets per user"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='datasets')
    name = models.CharField(max_length=255)
    csv_file = models.FileField(upload_to='datasets/')
    row_count = models.IntegerField(default=0)
    column_count = models.IntegerField(default=0)
    columns_info = models.JSONField(default=list, blank=True)  # list of column names
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.row_count} rows × {self.column_count} cols)"

    class Meta:
        ordering = ['-created_at']


class Project(models.Model):
    """Projects to organize experiments"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='projects')
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return self.name
    
    class Meta:
        ordering = ['-created_at']
        unique_together = ['user', 'name']


class SavedModel(models.Model):
    """A trained model explicitly saved by the user, ready for predictions"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='saved_models')
    project = models.ForeignKey(
        'Project', on_delete=models.SET_NULL, null=True, blank=True, related_name='saved_models'
    )
    experiment = models.ForeignKey(
        'MLExperiment', on_delete=models.SET_NULL, null=True, blank=True, related_name='saved_versions'
    )
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    algorithm = models.CharField(max_length=100, blank=True)
    feature_columns = models.JSONField(default=list, blank=True)
    target_column = models.CharField(max_length=255, blank=True)
    score = models.FloatField(null=True, blank=True)
    metric = models.CharField(max_length=50, blank=True)
    trained_model = models.BinaryField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.name} ({self.algorithm})"

    class Meta:
        ordering = ['-created_at']


class MLExperiment(models.Model):
    """Stores ML pipeline experiment data"""
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='experiments', null=True, blank=True)
    name = models.CharField(max_length=255, default="Unnamed Experiment")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    # File upload — either a fresh upload or linked to a saved Dataset
    csv_file = models.FileField(upload_to='datasets/', null=True, blank=True)
    dataset = models.ForeignKey(
        'Dataset', on_delete=models.SET_NULL,
        null=True, blank=True, related_name='experiments'
    )
    
    # Target column
    target_column = models.CharField(max_length=255, null=True, blank=True)
    
    # Processing options (stored as JSON)
    processing_options = models.JSONField(default=dict, blank=True)
    
    # Selected features (stored as JSON array)
    feature_columns = models.JSONField(default=list, blank=True)
    
    # Selected models (stored as JSON array)
    selected_models = models.JSONField(default=list, blank=True)

    # Per-model custom hyperparameters { "RandomForest": { "n_estimators": "200" }, ... }
    model_params = models.JSONField(default=dict, blank=True)
    
    # Selected metric
    metric_name = models.CharField(max_length=100, null=True, blank=True)
    
    # Results (stored as JSON)
    results = models.JSONField(default=dict, blank=True)
    
    # Best model
    best_model = models.CharField(max_length=100, null=True, blank=True)
    best_score = models.FloatField(null=True, blank=True)
    
    # Trained model (pickle binary)
    trained_model = models.BinaryField(null=True, blank=True)

    # Train/test split ratio (test fraction, e.g. 0.2 = 80/20)
    test_size = models.FloatField(default=0.2)

    # ROC curve data per model (for binary classification)
    roc_curve_data = models.JSONField(default=dict, blank=True)

    # Current step in the pipeline
    current_step = models.IntegerField(default=1)
    
    def __str__(self):
        return f"{self.name} - Step {self.current_step}"

    @property
    def effective_csv_file(self):
        """Returns the csv_file field from the linked Dataset (if any), else own csv_file."""
        if self.dataset_id and self.dataset:
            return self.dataset.csv_file
        return self.csv_file

    class Meta:
        ordering = ['-created_at']

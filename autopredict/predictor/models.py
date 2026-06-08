from django.db import models
from django.contrib.auth.models import User


class Project(models.Model):
    """Model to organize experiments into projects"""
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    class Meta:
        ordering = ['-updated_at']
        unique_together = ['name', 'user']
    
    def __str__(self):
        return f"{self.name} ({self.user.username})"
    
    @property
    def experiment_count(self):
        return self.experiments.count()
    
    @property
    def best_score_across_experiments(self):
        experiments = self.experiments.filter(best_score__isnull=False)
        if experiments.exists():
            return experiments.aggregate(models.Max('best_score'))['best_score__max']
        return None


def dataset_upload_path(instance, filename):
    """Generate upload path based on project"""
    if instance.project:
        return f'projects/project_{instance.project.id}/datasets/{filename}'
    else:
        return f'datasets/standalone/{filename}'


def mlexperiment_model_path(instance, filename):
    """Generate upload path for MLExperiment models based on project"""
    if instance.project:
        return f'projects/project_{instance.project.id}/models/{filename}'
    else:
        return f'models/standalone/{filename}'


class DatasetUpload(models.Model):
    """Model to store uploaded datasets"""
    file = models.FileField(upload_to=dataset_upload_path)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    session_key = models.CharField(max_length=255, null=True, blank=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, null=True, blank=True, related_name='datasets')
    name = models.CharField(max_length=255, blank=True)
    description = models.TextField(blank=True)

    @property
    def filename(self):
        """Get the filename from the file field"""
        import os
        return os.path.basename(self.file.name) if self.file else 'Unknown'
    
    @property
    def display_name(self):
        """Get display name with timestamp"""
        if self.name:
            return f"{self.name} ({self.uploaded_at.strftime('%b %d, %Y %I:%M %p')})"
        return f"{self.filename} ({self.uploaded_at.strftime('%b %d, %Y %I:%M %p')})"

    def __str__(self):
        return self.display_name


class MLExperiment(models.Model):
    """Model to store ML experiment results"""
    project = models.ForeignKey(Project, on_delete=models.CASCADE, null=True, blank=True, related_name='experiments')
    dataset = models.ForeignKey(DatasetUpload, on_delete=models.CASCADE)
    target_column = models.CharField(max_length=255)
    features = models.JSONField()
    processing_options = models.JSONField()
    selected_models = models.JSONField()
    metric_name = models.CharField(max_length=100)
    results = models.JSONField(null=True, blank=True)
    best_model = models.CharField(max_length=100, null=True, blank=True)
    best_score = models.FloatField(null=True, blank=True)
    hyperparameter_tuning = models.BooleanField(default=False)
    tuning_method = models.CharField(max_length=50, null=True, blank=True)
    best_params = models.JSONField(null=True, blank=True)
    custom_params = models.JSONField(null=True, blank=True)
    model_saved = models.BooleanField(default=False)
    model_file = models.FileField(upload_to=mlexperiment_model_path, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    session_key = models.CharField(max_length=255, null=True, blank=True)
    user = models.ForeignKey('auth.User', on_delete=models.CASCADE, null=True, blank=True)

    def __str__(self):
        return f"Experiment {self.id} - {self.target_column}"

    class Meta:
        ordering = ['-created_at']


def pretrained_model_upload_path(instance, filename):
    """Generate upload path for pretrained models"""
    if instance.user:
        return f'users/user_{instance.user.id}/pretrained_models/{filename}'
    else:
        return f'pretrained_models/{filename}'


class PretrainedModel(models.Model):
    """Model to store uploaded pretrained models"""
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    model_file = models.FileField(upload_to=pretrained_model_upload_path)
    features = models.JSONField(help_text="List of feature names expected by the model")
    model_type = models.CharField(max_length=100, help_text="Type of model (e.g., RandomForest, XGBoost)")
    uploaded_at = models.DateTimeField(auto_now_add=True)
    user = models.ForeignKey('auth.User', on_delete=models.CASCADE)
    is_active = models.BooleanField(default=True)
    
    class Meta:
        ordering = ['-uploaded_at']
    
    def __str__(self):
        return f"{self.name} ({self.model_type})"


class Prediction(models.Model):
    """Model to store predictions made using pretrained models"""
    pretrained_model = models.ForeignKey(PretrainedModel, on_delete=models.CASCADE)
    input_data = models.JSONField()
    prediction = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
    user = models.ForeignKey('auth.User', on_delete=models.CASCADE)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Prediction {self.id} - {self.pretrained_model.name}"


class Dashboard(models.Model):
    """Model to store custom dashboard configurations"""
    CHART_TYPES = [
        ('bar', 'Bar Chart'),
        ('line', 'Line Chart'),
        ('scatter', 'Scatter Plot'),
        ('pie', 'Pie Chart'),
        ('histogram', 'Histogram'),
        ('box', 'Box Plot'),
        ('heatmap', 'Heatmap'),
    ]
    
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    dataset = models.ForeignKey(DatasetUpload, on_delete=models.CASCADE)
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, null=True, blank=True, related_name='dashboards')
    charts = models.JSONField(default=list, help_text="List of chart configurations")
    layout = models.JSONField(default=dict, help_text="Dashboard layout configuration")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_public = models.BooleanField(default=False)
    
    class Meta:
        ordering = ['-updated_at']
    
    def __str__(self):
        return f"{self.name} - {self.user.username}"


class DashboardWidget(models.Model):
    """Model to store individual dashboard widgets/charts"""
    CHART_TYPES = [
        ('bar', 'Bar Chart'),
        ('line', 'Line Chart'),
        ('scatter', 'Scatter Plot'),
        ('pie', 'Pie Chart'),
        ('histogram', 'Histogram'),
        ('box', 'Box Plot'),
        ('heatmap', 'Heatmap'),
        ('table', 'Data Table'),
        ('metric', 'Single Metric'),
    ]
    
    dashboard = models.ForeignKey(Dashboard, on_delete=models.CASCADE, related_name='widgets')
    title = models.CharField(max_length=255)
    chart_type = models.CharField(max_length=20, choices=CHART_TYPES)
    x_column = models.CharField(max_length=255, blank=True, null=True)
    y_column = models.CharField(max_length=255, blank=True, null=True)
    color_column = models.CharField(max_length=255, blank=True, null=True)
    aggregation = models.CharField(max_length=50, blank=True, null=True, help_text="sum, avg, count, min, max")
    filters = models.JSONField(default=dict, blank=True)
    config = models.JSONField(default=dict, help_text="Additional chart configuration")
    position = models.IntegerField(default=0)
    width = models.IntegerField(default=6, help_text="Grid width (1-12)")
    height = models.IntegerField(default=400, help_text="Height in pixels")
    page = models.CharField(max_length=100, default='Page 1', help_text="Dashboard page/tab name")
    
    # Drill-through configuration
    enable_drillthrough = models.BooleanField(default=False, help_text="Enable click-through filtering")
    drillthrough_dashboard = models.ForeignKey('Dashboard', on_delete=models.SET_NULL, null=True, blank=True, related_name='drillthrough_sources', help_text="Target dashboard for drill-through")
    drillthrough_column = models.CharField(max_length=255, blank=True, null=True, help_text="Column to use as filter on drill-through")
    drillthrough_page = models.CharField(max_length=100, blank=True, null=True, help_text="Target page/tab for drill-through (for same dashboard)")
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['position']
    
    def __str__(self):
        return f"{self.title} ({self.chart_type})"


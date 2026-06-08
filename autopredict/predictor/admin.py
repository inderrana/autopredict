from django.contrib import admin
from django.utils.html import format_html
from .models import DatasetUpload, MLExperiment, PretrainedModel, Prediction, Project, Dashboard, DashboardWidget


@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ['name', 'user', 'experiment_count_display', 'best_score_display', 'is_active', 'created_at']
    list_filter = ['is_active', 'created_at', 'user']
    search_fields = ['name', 'description', 'user__username']
    readonly_fields = ['created_at', 'updated_at', 'experiment_count_display']
    
    fieldsets = (
        ('Project Information', {
            'fields': ('name', 'description', 'user', 'is_active')
        }),
        ('Statistics', {
            'fields': ('experiment_count_display', 'created_at', 'updated_at')
        }),
    )
    
    def experiment_count_display(self, obj):
        count = obj.experiment_count
        return format_html(
            '<span style="font-weight: bold; color: #4f46e5;">{}</span> experiments',
            count
        )
    experiment_count_display.short_description = 'Experiments'
    
    def best_score_display(self, obj):
        score = obj.best_score_across_experiments
        if score:
            return format_html(
                '<span style="color: #10b981; font-weight: bold;">{:.4f}</span>',
                score
            )
        return "—"
    best_score_display.short_description = 'Best Score'


@admin.register(DatasetUpload)
class DatasetUploadAdmin(admin.ModelAdmin):
    list_display = ['get_filename', 'uploaded_at', 'file_size_display', 'session_key']
    list_filter = ['uploaded_at']
    search_fields = ['file', 'session_key']
    readonly_fields = ['uploaded_at', 'file_size_display']
    
    def get_filename(self, obj):
        """Display filename"""
        return obj.filename
    get_filename.short_description = 'Filename'
    
    def file_size_display(self, obj):
        """Display file size in human-readable format"""
        try:
            size = obj.file.size
            for unit in ['B', 'KB', 'MB', 'GB']:
                if size < 1024.0:
                    return f"{size:.1f} {unit}"
                size /= 1024.0
        except:
            return "N/A"
    file_size_display.short_description = 'File Size'


@admin.register(MLExperiment)
class MLExperimentAdmin(admin.ModelAdmin):
    list_display = ['id', 'project_display', 'user_display', 'dataset_display', 'best_model', 'best_score_display', 
                    'tuning_status', 'model_status', 'created_at']
    list_filter = ['project', 'best_model', 'hyperparameter_tuning', 'model_saved', 'created_at', 'user']
    search_fields = ['dataset__filename', 'target_column', 'best_model', 'user__username', 'project__name']
    readonly_fields = ['created_at', 'results_display', 'params_display']
    date_hierarchy = 'created_at'
    
    fieldsets = (
        ('Basic Information', {
            'fields': ('user', 'project', 'dataset', 'target_column', 'created_at')
        }),
        ('Configuration', {
            'fields': ('features', 'processing_options', 'selected_models', 'metric_name')
        }),
        ('Results', {
            'fields': ('best_model', 'best_score', 'results_display')
        }),
        ('Hyperparameter Tuning', {
            'fields': ('hyperparameter_tuning', 'tuning_method', 'params_display'),
            'classes': ('collapse',)
        }),
        ('Model Persistence', {
            'fields': ('model_saved', 'model_file'),
            'classes': ('collapse',)
        }),
        ('Session', {
            'fields': ('session_key',),
            'classes': ('collapse',)
        }),
    )
    
    def user_display(self, obj):
        if obj.user:
            return format_html('<strong>{}</strong>', obj.user.username)
        return '-'
    user_display.short_description = 'User'
    
    def project_display(self, obj):
        if obj.project:
            return format_html('<span style="color: #4f46e5; font-weight: 500;">{}</span>', obj.project.name)
        return format_html('<span style="color: #94a3b8;">No project</span>')
    project_display.short_description = 'Project'
    
    def dataset_display(self, obj):
        return obj.dataset.filename
    dataset_display.short_description = 'Dataset'
    
    def best_score_display(self, obj):
        if obj.best_score is not None:
            return format_html('<span style="color: #10b981; font-weight: bold;">{}</span>', f'{obj.best_score:.4f}')
        return '-'
    best_score_display.short_description = 'Best Score'
    
    def tuning_status(self, obj):
        if obj.hyperparameter_tuning:
            return format_html('<span style="color: #10b981;">✓ Tuned ({})</span>', obj.tuning_method or 'N/A')
        return format_html('<span style="color: #64748b;">No tuning</span>')
    tuning_status.short_description = 'Tuning'
    
    def model_status(self, obj):
        if obj.model_saved:
            return format_html('<span style="color: #3b82f6;">✓ Saved</span>')
        return format_html('<span style="color: #94a3b8;">Not saved</span>')
    model_status.short_description = 'Model'
    
    def results_display(self, obj):
        """Display results in a formatted way"""
        if not obj.results:
            return "No results"
        
        html = '<table style="width: 100%; border-collapse: collapse;">'
        html += '<tr style="background: #f1f5f9;"><th style="padding: 8px; text-align: left;">Model</th>'
        
        # Get metric names from first result
        first_model = list(obj.results.keys())[0]
        metrics = obj.results[first_model].keys()
        
        for metric in metrics:
            html += f'<th style="padding: 8px; text-align: right;">{metric}</th>'
        html += '</tr>'
        
        for model, scores in obj.results.items():
            bg = '#e0f2fe' if model == obj.best_model else 'white'
            html += f'<tr style="background: {bg};"><td style="padding: 8px;"><strong>{model}</strong></td>'
            for metric in metrics:
                html += f'<td style="padding: 8px; text-align: right;">{scores.get(metric, 0):.4f}</td>'
            html += '</tr>'
        
        html += '</table>'
        return format_html(html)
    results_display.short_description = 'Model Results'
    
    def params_display(self, obj):
        """Display best parameters in formatted way"""
        if not obj.best_params:
            return "No parameters"
        
        html = '<div style="font-family: monospace; background: #f8fafc; padding: 10px; border-radius: 4px;">'
        for model, params in obj.best_params.items():
            html += f'<strong>{model}:</strong><br>'
            for key, value in params.items():
                html += f'&nbsp;&nbsp;{key}: {value}<br>'
            html += '<br>'
        html += '</div>'
        return format_html(html)
    params_display.short_description = 'Best Parameters'


# Customize admin site header and title
admin.site.site_header = "AutoPredict Admin"
admin.site.site_title = "AutoPredict Admin Portal"
admin.site.index_title = "Welcome to AutoPredict Administration"


@admin.register(PretrainedModel)
class PretrainedModelAdmin(admin.ModelAdmin):
    list_display = ['name', 'model_type', 'user', 'feature_count', 'is_active', 'uploaded_at']
    list_filter = ['model_type', 'is_active', 'uploaded_at', 'user']
    search_fields = ['name', 'description', 'model_type', 'user__username']
    readonly_fields = ['uploaded_at']
    
    def feature_count(self, obj):
        return len(obj.features) if obj.features else 0
    feature_count.short_description = 'Features'


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['id', 'pretrained_model', 'user', 'prediction_value', 'created_at']
    list_filter = ['pretrained_model', 'created_at', 'user']
    search_fields = ['pretrained_model__name', 'user__username']
    readonly_fields = ['created_at', 'input_display', 'prediction_display']
    
    fieldsets = (
        ('Basic Information', {
            'fields': ('pretrained_model', 'user', 'created_at')
        }),
        ('Data', {
            'fields': ('input_display', 'prediction_display')
        }),
    )
    
    def prediction_value(self, obj):
        try:
            pred = obj.prediction.get('prediction', [None])[0]
            return format_html('<span class="badge bg-success">{}</span>', pred)
        except:
            return 'N/A'
    prediction_value.short_description = 'Prediction'
    
    def input_display(self, obj):
        if not obj.input_data:
            return "No input data"
        
        html = '<table style="width: 100%; border-collapse: collapse;">'
        for key, value in obj.input_data.items():
            html += f'<tr><td style="padding: 4px;"><strong>{key}:</strong></td><td style="padding: 4px;">{value}</td></tr>'
        html += '</table>'
        return format_html(html)
    input_display.short_description = 'Input Data'
    
    def prediction_display(self, obj):
        if not obj.prediction:
            return "No prediction"
        
        html = '<div style="font-family: monospace; background: #f8fafc; padding: 10px; border-radius: 4px;">'
        html += f'<strong>Prediction:</strong> {obj.prediction.get("prediction", "N/A")}<br>'
        
        if 'probability' in obj.prediction:
            html += '<strong>Probabilities:</strong><br>'
            probs = obj.prediction['probability']
            if probs and len(probs) > 0:
                for i, prob in enumerate(probs[0]):
                    html += f'&nbsp;&nbsp;Class {i}: {prob:.4f}<br>'
        
        html += '</div>'
        return format_html(html)
    prediction_display.short_description = 'Prediction Result'


class DashboardWidgetInline(admin.TabularInline):
    model = DashboardWidget
    fk_name = 'dashboard'  # Specify which FK to use since we have two
    extra = 0
    fields = ['title', 'chart_type', 'x_column', 'y_column', 'position', 'width']
    readonly_fields = ['created_at']


@admin.register(Dashboard)
class DashboardAdmin(admin.ModelAdmin):
    list_display = ['name', 'user', 'dataset_display', 'widget_count', 'is_public', 'updated_at']
    list_filter = ['is_public', 'created_at', 'user']
    search_fields = ['name', 'description', 'user__username']
    readonly_fields = ['created_at', 'updated_at']
    inlines = [DashboardWidgetInline]
    
    fieldsets = (
        ('Dashboard Information', {
            'fields': ('name', 'description', 'user', 'dataset', 'is_public')
        }),
        ('Configuration', {
            'fields': ('charts', 'layout'),
            'classes': ('collapse',)
        }),
        ('Metadata', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )
    
    def dataset_display(self, obj):
        return obj.dataset.filename
    dataset_display.short_description = 'Dataset'
    
    def widget_count(self, obj):
        count = obj.widgets.count()
        return format_html('<span style="font-weight: bold; color: #4f46e5;">{}</span>', count)
    widget_count.short_description = 'Widgets'


@admin.register(DashboardWidget)
class DashboardWidgetAdmin(admin.ModelAdmin):
    list_display = ['title', 'dashboard', 'chart_type', 'x_column', 'y_column', 'position', 'width']
    list_filter = ['chart_type', 'dashboard__user', 'created_at']
    search_fields = ['title', 'dashboard__name']
    readonly_fields = ['created_at', 'updated_at']
    
    fieldsets = (
        ('Widget Information', {
            'fields': ('dashboard', 'title', 'chart_type')
        }),
        ('Data Configuration', {
            'fields': ('x_column', 'y_column', 'color_column', 'aggregation', 'filters')
        }),
        ('Layout', {
            'fields': ('position', 'width', 'height')
        }),
        ('Advanced', {
            'fields': ('config', 'created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )

from django.contrib import admin
from .models import MLExperiment, SavedModel

@admin.register(MLExperiment)
class MLExperimentAdmin(admin.ModelAdmin):
    list_display = ['id', 'created_at', 'current_step', 'target_column', 'best_model', 'best_score']
    list_filter = ['created_at', 'current_step']
    search_fields = ['target_column', 'best_model']
    readonly_fields = ['created_at', 'updated_at']


@admin.register(SavedModel)
class SavedModelAdmin(admin.ModelAdmin):
    list_display = ['id', 'name', 'algorithm', 'score', 'user', 'project', 'created_at']
    list_filter = ['created_at', 'algorithm']
    search_fields = ['name', 'algorithm', 'user__username']
    readonly_fields = ['created_at', 'updated_at']

from django import forms
from .models import MLExperiment

class UploadCSVForm(forms.ModelForm):
    class Meta:
        model = MLExperiment
        fields = ['csv_file']
        widgets = {
            'csv_file': forms.FileInput(attrs={'class': 'form-control', 'accept': '.csv'})
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['csv_file'].required = False  # not required when using a saved dataset


class TargetColumnForm(forms.Form):
    target_column = forms.ChoiceField(
        choices=[],
        widget=forms.Select(attrs={'class': 'form-select'})
    )
    
    def __init__(self, *args, columns=None, **kwargs):
        super().__init__(*args, **kwargs)
        if columns:
            self.fields['target_column'].choices = [(col, col) for col in columns]


class ProcessingOptionsForm(forms.Form):
    MISSING_CHOICES = [
        ('mean', 'Replace with Mean (numeric)'),
        ('median', 'Replace with Median (numeric)'),
        ('mode', 'Replace with Mode (all columns)'),
        ('drop', 'Drop rows with missing values'),
    ]
    handle_missing = forms.ChoiceField(
        choices=MISSING_CHOICES,
        initial='mean',
        widget=forms.Select(attrs={'class': 'form-control'})
    )
    normalize = forms.BooleanField(
        required=False,
        initial=True,
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )


class FeatureSelectionForm(forms.Form):
    selected_features = forms.MultipleChoiceField(
        choices=[],
        widget=forms.CheckboxSelectMultiple(attrs={'class': 'form-check-input'}),
        required=True
    )
    
    def __init__(self, *args, features=None, **kwargs):
        super().__init__(*args, **kwargs)
        if features:
            self.fields['selected_features'].choices = [(f, f) for f in features]


class ModelSelectionForm(forms.Form):
    MODEL_CHOICES = [
        ('LogisticRegression', 'Logistic Regression'),
        ('DecisionTree', 'Decision Tree'),
        ('RandomForest', 'Random Forest'),
        ('GradientBoosting', 'Gradient Boosting'),
        ('XGB', 'XGBoost'),
        ('LGBM', 'LightGBM'),
        ('SVC', 'Support Vector Classifier'),
    ]
    
    selected_models = forms.MultipleChoiceField(
        choices=MODEL_CHOICES,
        widget=forms.CheckboxSelectMultiple(attrs={'class': 'form-check-input'}),
        initial=[choice[0] for choice in MODEL_CHOICES],
        required=True
    )


class MetricSelectionForm(forms.Form):
    METRIC_CHOICES = [
        ('F1 Score', 'F1 Score'),
        ('ROC AUC', 'ROC AUC'),
        ('Log Loss', 'Log Loss'),
    ]
    
    metric_name = forms.ChoiceField(
        choices=METRIC_CHOICES,
        widget=forms.Select(attrs={'class': 'form-select'}),
        initial='F1 Score'
    )

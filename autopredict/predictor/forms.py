from django import forms
from .models import DatasetUpload, PretrainedModel, Project, Dashboard, DashboardWidget
import json


class DatasetUploadForm(forms.ModelForm):
    """Form for uploading CSV files"""
    
    class Meta:
        model = DatasetUpload
        fields = ['file']
        widgets = {
            'file': forms.FileInput(attrs={
                'class': 'form-control',
                'accept': '.csv'
            })
        }

    def clean_file(self):
        file = self.cleaned_data.get('file')
        if file:
            if not file.name.endswith('.csv'):
                raise forms.ValidationError('Only CSV files are allowed.')
            # Limit file size to 50MB
            if file.size > 50 * 1024 * 1024:
                raise forms.ValidationError('File size must be less than 50MB.')
        return file


class ProcessingOptionsForm(forms.Form):
    """Form for data processing options"""
    auto_process = forms.BooleanField(
        required=False, 
        initial=True,
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    num_poly = forms.BooleanField(
        required=False,
        label='Add polynomial features',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    trans_cat_dt = forms.BooleanField(
        required=False,
        label='Categorical remapping (DT)',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    trans_num_dt = forms.BooleanField(
        required=False,
        label='Discretize numeric (DT)',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    trans_num_ef = forms.BooleanField(
        required=False,
        label='Discretize numeric (Equal frequency)',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    trans_num_ew = forms.BooleanField(
        required=False,
        label='Discretize numeric (Equal width)',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    repr_dummy = forms.BooleanField(
        required=False,
        initial=True,
        label='Dummy coding',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    repr_woe = forms.BooleanField(
        required=False,
        label='Weight-of-Evidence',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )
    drop_cat = forms.BooleanField(
        required=False,
        initial=True,
        label='Drop categorical variables',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )


class PretrainedModelUploadForm(forms.ModelForm):
    """Form for uploading pretrained models"""
    features_text = forms.CharField(
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 4,
            'placeholder': 'Enter feature names, one per line or comma-separated'
        }),
        help_text='Enter the feature names that the model expects (in order)',
        label='Feature Names'
    )
    
    class Meta:
        model = PretrainedModel
        fields = ['name', 'description', 'model_file', 'model_type']
        widgets = {
            'name': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'e.g., My Trained Model'}),
            'description': forms.Textarea(attrs={'class': 'form-control', 'rows': 3, 'placeholder': 'Optional description'}),
            'model_file': forms.FileInput(attrs={'class': 'form-control', 'accept': '.pkl,.pickle,.joblib'}),
            'model_type': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'e.g., RandomForest, XGBoost'}),
        }
    
    def clean_model_file(self):
        file = self.cleaned_data.get('model_file')
        if file:
            allowed_extensions = ['.pkl', '.pickle', '.joblib']
            if not any(file.name.endswith(ext) for ext in allowed_extensions):
                raise forms.ValidationError('Only .pkl, .pickle, or .joblib files are allowed.')
            # Limit file size to 100MB
            if file.size > 100 * 1024 * 1024:
                raise forms.ValidationError('File size must be less than 100MB.')
        return file
    
    def clean_features_text(self):
        features_text = self.cleaned_data.get('features_text')
        if features_text:
            # Parse features from text (comma or newline separated)
            if ',' in features_text:
                features = [f.strip() for f in features_text.split(',') if f.strip()]
            else:
                features = [f.strip() for f in features_text.split('\n') if f.strip()]
            
            if not features:
                raise forms.ValidationError('Please enter at least one feature name.')
            
            return features
        raise forms.ValidationError('Feature names are required.')
    
    def save(self, commit=True):
        instance = super().save(commit=False)
        instance.features = self.cleaned_data['features_text']
        if commit:
            instance.save()
        return instance


class PredictionInputForm(forms.Form):
    """Form for making predictions with pretrained models"""
    def __init__(self, *args, features=None, **kwargs):
        super().__init__(*args, **kwargs)
        if features:
            for feature in features:
                self.fields[feature] = forms.CharField(
                    label=feature,
                    widget=forms.TextInput(attrs={
                        'class': 'form-control',
                        'placeholder': f'Enter {feature} value'
                    })
                )


class ProjectForm(forms.ModelForm):
    """Form for creating/editing projects"""
    class Meta:
        model = Project
        fields = ['name', 'description', 'is_active']
        widgets = {
            'name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Enter project name'
            }),
            'description': forms.Textarea(attrs={
                'class': 'form-control',
                'rows': 3,
                'placeholder': 'Enter project description (optional)'
            }),
            'is_active': forms.CheckboxInput(attrs={
                'class': 'form-check-input'
            })
        }


class DashboardForm(forms.ModelForm):
    """Form for creating/editing dashboards"""
    class Meta:
        model = Dashboard
        fields = ['name', 'description', 'project', 'dataset', 'is_public']
        widgets = {
            'name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Enter dashboard name'
            }),
            'description': forms.Textarea(attrs={
                'class': 'form-control',
                'rows': 3,
                'placeholder': 'Enter dashboard description (optional)'
            }),
            'project': forms.Select(attrs={
                'class': 'form-select'
            }),
            'dataset': forms.Select(attrs={
                'class': 'form-select'
            }),
            'is_public': forms.CheckboxInput(attrs={
                'class': 'form-check-input'
            })
        }
    
    def __init__(self, *args, **kwargs):
        user = kwargs.pop('user', None)
        super().__init__(*args, **kwargs)
        if user:
            from .models import Project
            self.fields['project'].queryset = Project.objects.filter(user=user, is_active=True)
            self.fields['project'].required = False


class DashboardWidgetForm(forms.ModelForm):
    """Form for creating/editing dashboard widgets"""
    class Meta:
        model = DashboardWidget
        fields = ['title', 'chart_type', 'x_column', 'y_column', 'color_column', 
                  'aggregation', 'width', 'height', 'page', 'enable_drillthrough', 
                  'drillthrough_dashboard', 'drillthrough_column', 'drillthrough_page']
        widgets = {
            'title': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Widget title'
            }),
            'chart_type': forms.Select(attrs={
                'class': 'form-select'
            }),
            'x_column': forms.Select(attrs={
                'class': 'form-select'
            }),
            'y_column': forms.Select(attrs={
                'class': 'form-select'
            }),
            'color_column': forms.Select(attrs={
                'class': 'form-select'
            }),
            'aggregation': forms.Select(attrs={
                'class': 'form-select'
            }, choices=[
                ('', 'None'),
                ('count', 'Count'),
                ('sum', 'Sum'),
                ('avg', 'Average'),
                ('min', 'Minimum'),
                ('max', 'Maximum'),
            ]),
            'width': forms.NumberInput(attrs={
                'class': 'form-control',
                'min': 1,
                'max': 12,
                'value': 6
            }),
            'height': forms.NumberInput(attrs={
                'class': 'form-control',
                'min': 200,
                'max': 1000,
                'value': 400
            }),
            'page': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Page 1',
                'list': 'pagesList'
            }),
            'enable_drillthrough': forms.CheckboxInput(attrs={
                'class': 'form-check-input'
            }),
            'drillthrough_dashboard': forms.Select(attrs={
                'class': 'form-select'
            }),
            'drillthrough_column': forms.Select(attrs={
                'class': 'form-select'
            }),
            'drillthrough_page': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Target page name',
                'list': 'pagesListDrill'
            })
        }
    
    def __init__(self, *args, dataset_columns=None, user=None, dashboard=None, **kwargs):
        super().__init__(*args, **kwargs)
        
        if dataset_columns:
            column_choices = [('', '-- Select Column --')] + [(col, col) for col in dataset_columns]
            self.fields['x_column'].widget.choices = column_choices
            self.fields['y_column'].widget.choices = column_choices
            self.fields['color_column'].widget.choices = [('', '-- None --')] + [(col, col) for col in dataset_columns]
            self.fields['color_column'].required = False
            self.fields['drillthrough_column'].widget.choices = column_choices
            self.fields['drillthrough_column'].required = False
        
        # Populate drillthrough dashboard choices with user's dashboards
        if user:
            dashboard_choices = [('', '-- Select Dashboard --')]
            dashboards = Dashboard.objects.filter(user=user)
            # Allow same dashboard for drill-through (enables filtering within same dashboard)
            dashboard_choices += [(d.id, d.name) for d in dashboards]
            self.fields['drillthrough_dashboard'].widget.choices = dashboard_choices
            self.fields['drillthrough_dashboard'].required = False


class ModelDownloadFormatForm(forms.Form):
    """Form for selecting model download format"""
    FORMAT_CHOICES = [
        ('pkl', 'Pickle (.pkl) - Standard Python format'),
        ('joblib', 'Joblib (.joblib) - Optimized for large numpy arrays'),
        ('json', 'JSON (.json) - Model metadata only'),
    ]
    
    format = forms.ChoiceField(
        choices=FORMAT_CHOICES,
        widget=forms.RadioSelect(attrs={'class': 'form-check-input'}),
        initial='pkl'
    )
    
    include_metadata = forms.BooleanField(
        required=False,
        initial=True,
        label='Include experiment metadata',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'})
    )

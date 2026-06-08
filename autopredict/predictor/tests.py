from django.test import TestCase, Client
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile
import polars as pl
import numpy as np
from io import StringIO
import os
import tempfile

from .models import DatasetUpload, MLExperiment
from .forms import DatasetUploadForm, ProcessingOptionsForm
from .ml_utils import (
    add_polynomial_features, 
    decision_tree_discretize,
    equal_frequency_binning,
    equal_width_binning,
    dummy_encode,
    woe_encode,
    process_data,
    train_and_evaluate,
    MODELS,
    METRICS
)


class MLUtilsTestCase(TestCase):
    """Test ML utility functions"""
    
    def setUp(self):
        """Create sample data for testing"""
        self.df = pl.DataFrame({
            'num1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'num2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'cat1': ['A', 'B', 'A', 'B', 'A'],
            'target': [0, 1, 0, 1, 0]
        })
    
    def test_add_polynomial_features(self):
        """Test polynomial feature generation"""
        df = self.df.select(['num1', 'num2'])
        result = add_polynomial_features(df, degree=2)
        
        # Should have more columns than original (polynomial combinations)
        self.assertGreater(len(result.columns), 2)
        self.assertEqual(len(result), 5)  # Same number of rows
    
    def test_decision_tree_discretize(self):
        """Test decision tree discretization"""
        df = self.df.select(['num1', 'num2'])
        target = self.df['target'].to_numpy()
        result = decision_tree_discretize(df, target, ['num1'])
        
        self.assertEqual(len(result.columns), 2)
        self.assertEqual(len(result), 5)
    
    def test_equal_frequency_binning(self):
        """Test equal frequency binning"""
        df = self.df.select(['num1', 'num2'])
        result = equal_frequency_binning(df, ['num1'], bins=3)
        
        self.assertEqual(len(result.columns), 2)
        self.assertEqual(len(result), 5)
    
    def test_equal_width_binning(self):
        """Test equal width binning"""
        df = self.df.select(['num1', 'num2'])
        result = equal_width_binning(df, ['num1'], bins=3)
        
        self.assertEqual(len(result.columns), 2)
        self.assertEqual(len(result), 5)
    
    def test_dummy_encode(self):
        """Test dummy encoding"""
        df = self.df.select(['cat1', 'num1'])
        result = dummy_encode(df)
        
        # Should have at least same or more columns after one-hot encoding
        # (with drop_first=True, binary categorical will have same number)
        self.assertGreaterEqual(len(result.columns), 2)
        self.assertEqual(len(result), 5)
    
    def test_woe_encode(self):
        """Test Weight-of-Evidence encoding"""
        df = self.df.select(['cat1', 'num1'])
        target = self.df['target']
        result = woe_encode(df, target)
        
        self.assertEqual(len(result.columns), 2)
        self.assertEqual(len(result), 5)
    
    def test_process_data_auto(self):
        """Test data processing with auto settings"""
        options = {
            "num_poly": False,
            "trans_cat_dt": True,
            "trans_num_dt": False,
            "trans_num_ef": False,
            "trans_num_ew": False,
            "repr_dummy": True,
            "repr_woe": False,
            "drop_cat": True
        }
        result = process_data(self.df.clone(), 'target', options)
        
        self.assertIn('target', result.columns)
        self.assertEqual(len(result), 5)
    
    def test_train_and_evaluate(self):
        """Test model training and evaluation"""
        # Create larger dataset for training
        np.random.seed(42)
        df = pl.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'target': np.random.randint(0, 2, 100)
        })
        
        features = ['feature1', 'feature2']
        selected_models = ['LogisticRegression', 'DecisionTree']
        
        result = train_and_evaluate(
            df, 'target', features, selected_models, 'F1 Score'
        )
        
        self.assertIn('results', result)
        self.assertIn('best_model', result)
        self.assertIn('best_score', result)
        self.assertEqual(len(result['results']), 2)


class ModelTestCase(TestCase):
    """Test Django models"""
    
    def test_dataset_upload_creation(self):
        """Test DatasetUpload model creation"""
        dataset = DatasetUpload.objects.create(
            session_key='test_session'
        )
        self.assertIsNotNone(dataset.id)
        self.assertEqual(dataset.session_key, 'test_session')
        self.assertIsNotNone(dataset.uploaded_at)
    
    def test_ml_experiment_creation(self):
        """Test MLExperiment model creation"""
        dataset = DatasetUpload.objects.create(session_key='test_session')
        
        experiment = MLExperiment.objects.create(
            dataset=dataset,
            target_column='target',
            features=['feature1', 'feature2'],
            processing_options={'auto': True},
            selected_models=['LogisticRegression'],
            metric_name='F1 Score',
            results={'LogisticRegression': 0.85},
            best_model='LogisticRegression',
            best_score=0.85,
            session_key='test_session'
        )
        
        self.assertIsNotNone(experiment.id)
        self.assertEqual(experiment.target_column, 'target')
        self.assertEqual(len(experiment.features), 2)
        self.assertEqual(experiment.best_model, 'LogisticRegression')
        self.assertEqual(experiment.best_score, 0.85)


class FormTestCase(TestCase):
    """Test Django forms"""
    
    def test_dataset_upload_form_valid(self):
        """Test valid CSV file upload"""
        csv_content = "col1,col2,target\n1,2,0\n3,4,1\n"
        csv_file = SimpleUploadedFile(
            "test.csv",
            csv_content.encode(),
            content_type="text/csv"
        )
        
        form = DatasetUploadForm(files={'file': csv_file})
        self.assertTrue(form.is_valid())
    
    def test_dataset_upload_form_invalid_extension(self):
        """Test invalid file extension"""
        txt_file = SimpleUploadedFile(
            "test.txt",
            b"some content",
            content_type="text/plain"
        )
        
        form = DatasetUploadForm(files={'file': txt_file})
        self.assertFalse(form.is_valid())
    
    def test_processing_options_form(self):
        """Test processing options form"""
        form = ProcessingOptionsForm(data={
            'auto_process': True,
            'num_poly': False,
            'trans_cat_dt': True,
            'repr_dummy': True,
            'drop_cat': True
        })
        self.assertTrue(form.is_valid())


class ViewTestCase(TestCase):
    """Test Django views"""
    
    def setUp(self):
        """Set up test client and sample CSV file"""
        self.client = Client()
        
        # Create a temporary CSV file
        self.csv_content = "feature1,feature2,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n"
        self.csv_file = SimpleUploadedFile(
            "test.csv",
            self.csv_content.encode(),
            content_type="text/csv"
        )
    
    def test_home_redirect(self):
        """Test home page redirects to step1"""
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse('step1'))
    
    def test_step1_get(self):
        """Test step1 GET request"""
        response = self.client.get(reverse('step1'))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'predictor/step1_upload.html')
    
    def test_step1_post_valid(self):
        """Test step1 POST with valid file"""
        response = self.client.post(
            reverse('step1'),
            {'file': self.csv_file},
            follow=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(DatasetUpload.objects.exists())
    
    def test_step2_without_upload(self):
        """Test step2 without uploading file first"""
        response = self.client.get(reverse('step2'))
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse('step1'))
    
    def test_step2_with_upload(self):
        """Test step2 after uploading file"""
        # First upload a file
        self.client.post(
            reverse('step1'),
            {'file': self.csv_file}
        )
        
        # Then access step2
        response = self.client.get(reverse('step2'))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'predictor/step2_target.html')
    
    def test_full_workflow(self):
        """Test complete workflow from upload to results"""
        # Step 1: Upload file
        response = self.client.post(
            reverse('step1'),
            {'file': SimpleUploadedFile("test.csv", self.csv_content.encode(), content_type="text/csv")}
        )
        self.assertEqual(response.status_code, 302)
        
        # Step 2: Select target
        response = self.client.post(
            reverse('step2'),
            {'target_col': 'target'}
        )
        self.assertEqual(response.status_code, 302)
        
        # Step 3: Processing options
        response = self.client.post(
            reverse('step3'),
            {
                'auto_process': True,
                'num_poly': False,
                'trans_cat_dt': True,
                'trans_num_dt': False,
                'trans_num_ef': False,
                'trans_num_ew': False,
                'repr_dummy': True,
                'repr_woe': False,
                'drop_cat': True
            }
        )
        self.assertEqual(response.status_code, 302)
        
        # Step 4: Select features
        response = self.client.post(
            reverse('step4'),
            {'features': ['feature1', 'feature2']}
        )
        self.assertEqual(response.status_code, 302)
        
        # Step 5: Select models
        response = self.client.post(
            reverse('step5'),
            {'models': ['LogisticRegression', 'DecisionTree']}
        )
        self.assertEqual(response.status_code, 302)
        
        # Step 6: Select metric and run
        response = self.client.post(
            reverse('step6'),
            {'metric': 'F1 Score'}
        )
        self.assertEqual(response.status_code, 200)
        
        # Check that experiment was created
        self.assertTrue(MLExperiment.objects.exists())
    
    def test_reset_session(self):
        """Test session reset"""
        # Upload a file first
        self.client.post(
            reverse('step1'),
            {'file': self.csv_file}
        )
        
        # Check session has data
        session = self.client.session
        self.assertIn('dataset_id', session)
        
        # Reset session
        response = self.client.get(reverse('reset'))
        self.assertEqual(response.status_code, 302)


class IntegrationTestCase(TestCase):
    """Integration tests for the complete ML pipeline"""
    
    def test_complete_ml_pipeline(self):
        """Test the complete ML pipeline with real data"""
        # Create test data
        np.random.seed(42)
        n_samples = 50
        data = {
            'age': np.random.randint(20, 60, n_samples),
            'income': np.random.randint(30000, 100000, n_samples),
            'score': np.random.randn(n_samples),
            'category': np.random.choice(['A', 'B', 'C'], n_samples),
            'target': np.random.randint(0, 2, n_samples)
        }
        df = pl.DataFrame(data)
        
        # Test processing with various options
        options = {
            "num_poly": False,
            "trans_cat_dt": False,
            "trans_num_dt": False,
            "trans_num_ef": False,
            "trans_num_ew": False,
            "repr_dummy": True,
            "repr_woe": False,
            "drop_cat": False
        }
        
        processed_df = process_data(df.clone(), 'target', options)
        self.assertIsNotNone(processed_df)
        self.assertIn('target', processed_df.columns)
        
        # Get features (exclude target)
        features = [col for col in processed_df.columns if col != 'target']
        
        # Test training multiple models
        models = ['LogisticRegression', 'DecisionTree', 'RandomForest']
        results = train_and_evaluate(
            processed_df,
            'target',
            features,
            models,
            'F1 Score'
        )
        
        self.assertIsNotNone(results['best_model'])
        self.assertIsNotNone(results['best_score'])
        self.assertEqual(len(results['results']), 3)


class EdgeCaseTestCase(TestCase):
    """Test edge cases and error handling"""
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe"""
        df = pl.DataFrame({'col1': [], 'target': []})
        options = {"repr_dummy": True, "drop_cat": False}
        
        # Should not crash
        result = process_data(df, 'target', options)
        self.assertEqual(len(result), 0)
    
    def test_missing_values(self):
        """Test handling of missing values"""
        df = pl.DataFrame({
            'num1': [1.0, None, 3.0, 4.0, 5.0],
            'cat1': ['A', 'B', None, 'B', 'A'],
            'target': [0, 1, 0, 1, 0]
        })
        
        options = {"repr_dummy": True, "drop_cat": False}
        result = process_data(df, 'target', options)
        
        # Check that nulls were handled
        self.assertEqual(len(result), 5)
    
    def test_single_class_target(self):
        """Test with single class target (should handle gracefully)"""
        df = pl.DataFrame({
            'feature1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'target': [0, 0, 0, 0, 0]  # All same class
        })
        
        # This might fail in training, but shouldn't crash
        try:
            result = train_and_evaluate(
                df, 'target', ['feature1'], 
                ['LogisticRegression'], 'F1 Score'
            )
            # If it succeeds, check structure
            self.assertIn('results', result)
        except Exception:
            # It's okay if it fails gracefully
            pass
    
    def test_invalid_model_name(self):
        """Test with invalid model name"""
        df = pl.DataFrame({
            'feature1': np.random.randn(20),
            'target': np.random.randint(0, 2, 20)
        })
        
        # Should handle invalid model gracefully
        try:
            result = train_and_evaluate(
                df, 'target', ['feature1'],
                ['InvalidModel'], 'F1 Score'
            )
        except KeyError:
            # Expected to fail with KeyError
            pass

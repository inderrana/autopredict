#!/usr/bin/env python3
"""
Example script for loading and using models downloaded from InsightFlow
Supports .pkl, .pickle, and .joblib formats
"""

import pickle
import joblib
import pandas as pd
import numpy as np


def load_model(model_path):
    """
    Load a trained model from InsightFlow
    
    Args:
        model_path (str): Path to the model file (.pkl, .pickle, or .joblib)
    
    Returns:
        tuple: (model, metadata) where model is the trained model and metadata contains experiment info
    """
    # Determine file format and load
    if model_path.endswith('.joblib'):
        bundle = joblib.load(model_path)
    else:  # .pkl or .pickle
        with open(model_path, 'rb') as f:
            bundle = pickle.load(f)
    
    # Extract model and metadata
    model = bundle['model']
    metadata = bundle['metadata']
    
    print(f"✓ Model loaded successfully!")
    print(f"  Model Type: {metadata['best_model']}")
    print(f"  Performance ({metadata['metric']}): {metadata['best_score']:.4f}")
    print(f"  Features: {', '.join(metadata['features'][:5])}{'...' if len(metadata['features']) > 5 else ''}")
    print(f"  Target: {metadata['target_column']}")
    
    return model, metadata


def make_predictions(model, metadata, data):
    """
    Make predictions using the loaded model
    
    Args:
        model: Trained sklearn model
        metadata: Model metadata from InsightFlow
        data: pandas DataFrame or numpy array with features
    
    Returns:
        numpy array: Predictions
    """
    features = metadata['features']
    
    # If data is a DataFrame, select only required features
    if isinstance(data, pd.DataFrame):
        # Ensure all required features are present
        missing_features = set(features) - set(data.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        X = data[features].values
    else:
        X = data
    
    # Make predictions
    predictions = model.predict(X)
    
    # Get probability predictions if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X)
        return predictions, probabilities
    
    return predictions


def main():
    """Example usage"""
    
    # === STEP 1: Load the model ===
    model_path = 'RandomForest_20251225_103045.pkl'  # Update with your model path
    model, metadata = load_model(model_path)
    
    # === STEP 2: Prepare your data ===
    # Example: Load new data from CSV
    # new_data = pd.read_csv('new_data.csv')
    
    # Or create sample data matching the required features
    features = metadata['features']
    sample_data = pd.DataFrame({
        feature: np.random.randn(5) for feature in features
    })
    
    print(f"\n📊 Sample data (first 3 rows):")
    print(sample_data.head(3))
    
    # === STEP 3: Make predictions ===
    print(f"\n🔮 Making predictions...")
    result = make_predictions(model, metadata, sample_data)
    
    if isinstance(result, tuple):
        predictions, probabilities = result
        print(f"\n✓ Predictions: {predictions}")
        print(f"✓ Probabilities:\n{probabilities}")
    else:
        predictions = result
        print(f"\n✓ Predictions: {predictions}")
    
    # === STEP 4: Use predictions ===
    # Add predictions to your dataframe
    sample_data[f'predicted_{metadata["target_column"]}'] = predictions
    
    print(f"\n📈 Results:")
    print(sample_data)
    
    # Optional: Save results
    # sample_data.to_csv('predictions.csv', index=False)
    # print(f"\n💾 Results saved to predictions.csv")


if __name__ == '__main__':
    """
    QUICK START:
    1. Download your trained model from InsightFlow (any format: .pkl, .pickle, .joblib)
    2. Update the model_path variable in main() function
    3. Prepare your data with the same features used during training
    4. Run this script: python model_usage_example.py
    
    REQUIREMENTS:
    pip install scikit-learn pandas numpy joblib
    
    Additional requirements based on your model:
    - XGBoost: pip install xgboost
    - LightGBM: pip install lightgbm
    - CatBoost: pip install catboost
    """
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure to:")
        print("1. Update model_path with your downloaded model file")
        print("2. Install required packages: pip install scikit-learn pandas numpy joblib")
        print("3. Ensure your data has all required features")

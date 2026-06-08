"""Hyperparameter tuning utilities"""
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import numpy as np


# Parameter grids for each model
PARAM_GRIDS = {
    "LogisticRegression": {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear']
    },
    "RidgeClassifier": {
        'alpha': [0.1, 1.0, 10.0, 100.0],
        'solver': ['auto', 'svd', 'cholesky']
    },
    "DecisionTree": {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    "RandomForest": {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10]
    },
    "ExtraTrees": {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10]
    },
    "GradientBoosting": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    },
    "AdaBoost": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0]
    },
    "XGBoost": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    },
    "LightGBM": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    },
    "SVC": {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto']
    },
    "MLP": {
        'hidden_layer_sizes': [(50,), (100,), (100, 50)],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive']
    },
    "KNN": {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}


MODEL_CLASSES = {
    "LogisticRegression": LogisticRegression,
    "RidgeClassifier": RidgeClassifier,
    "DecisionTree": DecisionTreeClassifier,
    "RandomForest": RandomForestClassifier,
    "ExtraTrees": ExtraTreesClassifier,
    "GradientBoosting": GradientBoostingClassifier,
    "AdaBoost": AdaBoostClassifier,
    "XGBoost": XGBClassifier,
    "LightGBM": LGBMClassifier,
    "SVC": SVC,
    "MLP": MLPClassifier,
    "NaiveBayes": GaussianNB,
    "KNN": KNeighborsClassifier
}


def tune_model(model_name, X_train, y_train, method='grid', cv=3, scoring='f1'):
    """
    Tune hyperparameters for a model
    
    Args:
        model_name: Name of the model
        X_train: Training features
        y_train: Training labels
        method: 'grid' for GridSearchCV, 'random' for RandomizedSearchCV
        cv: Number of cross-validation folds
        scoring: Scoring metric
    
    Returns:
        Best estimator and best parameters
    """
    # Skip tuning for models without param grids
    if model_name not in PARAM_GRIDS:
        return None, None
    
    # Get base model
    model_class = MODEL_CLASSES[model_name]
    
    # Special handling for specific models
    if model_name == "LogisticRegression":
        base_model = model_class(max_iter=2000, random_state=42)
    elif model_name == "XGBoost":
        base_model = model_class(eval_metric='logloss', random_state=42)
    elif model_name == "LightGBM":
        base_model = model_class(verbose=-1, random_state=42)
    elif model_name == "MLP":
        base_model = model_class(max_iter=1000, random_state=42)
    elif model_name == "NaiveBayes":
        # NaiveBayes has no hyperparameters to tune
        return None, None
    else:
        base_model = model_class(random_state=42) if 'random_state' in model_class().get_params() else model_class()
    
    param_grid = PARAM_GRIDS[model_name]
    
    if method == 'grid':
        search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
    else:  # random
        search = RandomizedSearchCV(
            base_model,
            param_grid,
            n_iter=10,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
    
    search.fit(X_train, y_train)
    
    return search.best_estimator_, search.best_params_

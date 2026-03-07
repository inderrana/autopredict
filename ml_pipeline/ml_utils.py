import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import pickle


def _build_model(model_name, params=None):
    """Instantiate a model by name, applying any custom hyperparameters."""
    p = params or {}

    def _p(name, default, cast=None):
        val = p.get(name)
        if val is None or str(val).strip() == '' or str(val) == 'None':
            return default
        try:
            return cast(val) if cast else val
        except (ValueError, TypeError):
            return default

    def _opt_int(name, default):
        """For params that can be None (unlimited depth etc.)"""
        val = p.get(name)
        if val is None or str(val).strip() in ('', 'None', '0'):
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    if model_name == 'LogisticRegression':
        return LogisticRegression(
            C=_p('C', 1.0, float),
            max_iter=_p('max_iter', 1000, int),
            solver=_p('solver', 'lbfgs'),
            penalty=_p('penalty', 'l2'),
        )
    elif model_name == 'DecisionTree':
        return DecisionTreeClassifier(
            max_depth=_opt_int('max_depth', 10),
            min_samples_split=_p('min_samples_split', 2, int),
            min_samples_leaf=_p('min_samples_leaf', 1, int),
            criterion=_p('criterion', 'gini'),
        )
    elif model_name == 'RandomForest':
        return RandomForestClassifier(
            n_estimators=_p('n_estimators', 100, int),
            max_depth=_opt_int('max_depth', None),
            min_samples_split=_p('min_samples_split', 2, int),
            max_features=_p('max_features', 'sqrt'),
            criterion=_p('criterion', 'gini'),
            random_state=42,
        )
    elif model_name == 'GradientBoosting':
        return GradientBoostingClassifier(
            n_estimators=_p('n_estimators', 100, int),
            learning_rate=_p('learning_rate', 0.1, float),
            max_depth=_p('max_depth', 3, int),
            subsample=_p('subsample', 1.0, float),
            min_samples_split=_p('min_samples_split', 2, int),
            random_state=42,
        )
    elif model_name == 'XGB':
        return XGBClassifier(
            n_estimators=_p('n_estimators', 100, int),
            learning_rate=_p('learning_rate', 0.1, float),
            max_depth=_p('max_depth', 6, int),
            subsample=_p('subsample', 1.0, float),
            colsample_bytree=_p('colsample_bytree', 1.0, float),
            reg_alpha=_p('reg_alpha', 0.0, float),
            reg_lambda=_p('reg_lambda', 1.0, float),
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
        )
    elif model_name == 'LGBM':
        return LGBMClassifier(
            n_estimators=_p('n_estimators', 100, int),
            learning_rate=_p('learning_rate', 0.1, float),
            max_depth=_p('max_depth', -1, int),
            num_leaves=_p('num_leaves', 31, int),
            min_child_samples=_p('min_child_samples', 20, int),
            subsample=_p('subsample', 1.0, float),
            verbose=-1,
            random_state=42,
        )
    elif model_name == 'SVC':
        return SVC(
            C=_p('C', 1.0, float),
            kernel=_p('kernel', 'rbf'),
            gamma=_p('gamma', 'scale'),
            degree=_p('degree', 3, int),
            probability=True,
            random_state=42,
        )
    return None


def add_polynomial_features(df, degree=2):
    num_cols = df.select_dtypes(include=np.number).columns
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    poly_df = pd.DataFrame(poly.fit_transform(df[num_cols]),
                           columns=poly.get_feature_names_out(num_cols),
                           index=df.index)
    return pd.concat([df.drop(columns=num_cols), poly_df], axis=1)


def decision_tree_discretize(df, target, features):
    for col in features:
        tree = DecisionTreeClassifier(max_depth=3)
        tree.fit(df[[col]], target)
        df[col] = tree.apply(df[[col]])
    return df


def equal_frequency_binning(df, features, bins=4):
    for col in features:
        df[col] = pd.qcut(df[col], q=bins, labels=False, duplicates='drop')
    return df


def equal_width_binning(df, features, bins=4):
    for col in features:
        df[col] = pd.cut(df[col], bins=bins, labels=False, duplicates='drop')
    return df


def dummy_encode(df):
    cat_cols = df.select_dtypes(include='object').columns
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def woe_encode(df, target):
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        grouped = df.groupby(col)[target].mean()
        woe_map = np.log((grouped + 1e-6) / (1 - grouped + 1e-6))
        df[col] = df[col].map(woe_map)
    return df


def process_data(df, target_col, feature_cols, options):
    """Process data for ML pipeline.
    options: {'handle_missing': 'mean'|'median'|'mode'|'drop', 'normalize': True|False}"""
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns

    # Handle missing values
    handle_missing = options.get('handle_missing', 'mean')
    if handle_missing == 'drop':
        mask = X.notna().all(axis=1)
        X = X[mask]
        y = y[mask]
    elif len(numeric_cols) > 0:
        strategy = 'mean' if handle_missing == 'mean' else ('median' if handle_missing == 'median' else 'most_frequent')
        imputer = SimpleImputer(strategy=strategy)
        X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

    # Encode categorical columns
    if len(categorical_cols) > 0:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Normalize
    if options.get('normalize', True):
        numeric_cols_now = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols_now) > 0:
            scaler = StandardScaler()
            X[numeric_cols_now] = scaler.fit_transform(X[numeric_cols_now])

    return X, y


# Models (kept for reference / legacy fallback)
MODELS = {
    "LogisticRegression": None,
    "DecisionTree": None,
    "RandomForest": None,
    "GradientBoosting": None,
    "XGB": None,
    "LGBM": None,
    "SVC": None,
}

MODEL_KEYS = list(MODELS.keys())


def run_ml_models(X, y, selected_models, metrics, test_size=0.2, model_params=None):
    """Run selected ML models and return results with trained best model and ROC curve data."""
    if test_size <= 0 or test_size >= 1:
        X_train, X_test, y_train, y_test = X, X, y, y   # 100% training
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    is_binary = len(y.unique()) == 2
    results = {}
    trained_models = {}
    roc_curve_data = {}
    
    for model_name in selected_models:
        if model_name not in MODEL_KEYS:
            continue
        params = (model_params or {}).get(model_name, {})
        model = _build_model(model_name, params)
        if model is None:
            continue
        
        model.fit(X_train, y_train)
        trained_models[model_name] = model
        
        y_pred = model.predict(X_test)
        
        model_results = {}
        if 'accuracy' in metrics:
            model_results['accuracy'] = accuracy_score(y_test, y_pred)
        if 'precision' in metrics:
            model_results['precision'] = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        if 'recall' in metrics:
            model_results['recall'] = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        if 'f1' in metrics:
            model_results['f1'] = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # ROC AUC and curve for binary classification
        if is_binary:
            try:
                y_prob = model.predict_proba(X_test)[:, 1]
                model_results['roc_auc'] = roc_auc_score(y_test, y_prob)
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_curve_data[model_name] = {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist(),
                    'auc': model_results['roc_auc']
                }
            except Exception:
                pass
        
        results[model_name] = model_results
    
    # Determine best model based on accuracy or f1
    metric_for_best = 'accuracy' if 'accuracy' in metrics else ('f1' if 'f1' in metrics else list(metrics)[0])
    best_model_name = max(results, key=lambda k: results[k].get(metric_for_best, 0))
    best_model = trained_models[best_model_name]
    best_score = results[best_model_name].get(metric_for_best, 0)
    
    # Pickle the best model
    model_pickle = pickle.dumps(best_model)
    
    return results, best_model_name, best_score, model_pickle, roc_curve_data

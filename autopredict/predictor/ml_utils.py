"""ML utility functions for data processing and model training"""
import polars as pl
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


# ============== MODELS & METRICS ==============
MODELS = {
    # Linear Models
    "LogisticRegression": LogisticRegression(max_iter=2000, solver='lbfgs'),
    "RidgeClassifier": RidgeClassifier(),
    
    # Tree-Based Models
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=42),
    
    # Boosting Models
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(verbose=-1, random_state=42),
    
    # Support Vector Machines
    "SVC": SVC(probability=True, random_state=42),
    
    # Neural Networks
    "MLP": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
    
    # Bayesian
    "NaiveBayes": GaussianNB(),
    
    # Instance-Based
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Add CatBoost if available
if CATBOOST_AVAILABLE:
    MODELS["CatBoost"] = CatBoostClassifier(verbose=0, random_state=42)


METRICS = {
    "F1 Score": lambda y_true, y_pred, y_prob: f1_score(y_true, y_pred),
    "ROC AUC": lambda y_true, y_pred, y_prob: roc_auc_score(y_true, y_prob[:, 1]),
    "Log Loss": lambda y_true, y_pred, y_prob: log_loss(y_true, y_prob)
}


# ============== DATA PROCESSING FUNCTIONS ==============
def add_polynomial_features(df, degree=2):
    """Add polynomial features to numeric columns"""
    num_cols = [col for col in df.columns if df[col].dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]]
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    poly_array = poly.fit_transform(df.select(num_cols).to_numpy())
    poly_cols = poly.get_feature_names_out(num_cols)
    poly_df = pl.DataFrame(poly_array, schema={col: pl.Float64 for col in poly_cols})
    
    # Drop numeric columns and concatenate with polynomial features
    df_non_num = df.drop(num_cols)
    return pl.concat([df_non_num, poly_df], how="horizontal")


def decision_tree_discretize(df, target, features):
    """Discretize features using decision tree"""
    for col in features:
        if col in df.columns:
            # Skip categorical columns or convert them to numeric first
            if df[col].dtype in [pl.Utf8, pl.Categorical]:
                # For categorical, create a simple encoding
                unique_vals = df[col].unique().sort()
                # Create mapping using replace
                col_encoded = df[col]
                for idx, val in enumerate(unique_vals.to_list()):
                    col_encoded = col_encoded.replace(val, idx)
                col_values = col_encoded.to_numpy().reshape(-1, 1)
            else:
                col_values = df[col].to_numpy().reshape(-1, 1)
            
            tree = DecisionTreeClassifier(max_depth=3)
            tree.fit(col_values, target)
            df = df.with_columns(pl.Series(name=col, values=tree.apply(col_values)))
    return df


def equal_frequency_binning(df, features, bins=4):
    """Discretize features using equal frequency binning"""
    for col in features:
        if col in df.columns:
            try:
                df = df.with_columns(
                    pl.col(col).qcut(bins, labels=[str(i) for i in range(bins)], allow_duplicates=True)
                    .cast(pl.Int32).alias(col)
                )
            except Exception:
                # If qcut fails (e.g., not enough unique values), assign all to bin 0
                df = df.with_columns(pl.lit(0).cast(pl.Int32).alias(col))
    return df


def equal_width_binning(df, features, bins=4):
    """Discretize features using equal width binning"""
    for col in features:
        if col in df.columns:
            col_min = df[col].min()
            col_max = df[col].max()
            
            # Handle case where all values are the same
            if col_min == col_max:
                # Just assign all to bin 0
                df = df.with_columns(pl.lit(0).cast(pl.Int32).alias(col))
                continue
            
            step = (col_max - col_min) / bins
            breaks = [col_min + step * i for i in range(bins + 1)]
            
            # Remove duplicate breaks
            breaks = sorted(list(set(breaks)))
            
            # If we have at least 2 unique breaks, we can use cut
            if len(breaks) >= 2:
                df = df.with_columns(
                    pl.col(col).cut(breaks=breaks, include_breaks=False)
                    .cast(pl.Int32).alias(col)
                )
            else:
                # Fallback: assign all to bin 0
                df = df.with_columns(pl.lit(0).cast(pl.Int32).alias(col))
    return df


def dummy_encode(df):
    """One-hot encode categorical variables"""
    cat_cols = [col for col in df.columns if df[col].dtype in [pl.Utf8, pl.Categorical]]
    if len(cat_cols) > 0:
        df = df.to_dummies(columns=cat_cols, drop_first=True)
    return df


def woe_encode(df, target):
    """Weight-of-Evidence encode categorical variables"""
    cat_cols = [col for col in df.columns if df[col].dtype in [pl.Utf8, pl.Categorical]]
    
    # Create a temporary dataframe with the target column for grouping
    target_name = 'target_col' if isinstance(target, pl.Series) else target
    if isinstance(target, pl.Series):
        df_with_target = df.with_columns(target.alias('target_col'))
    else:
        df_with_target = df
        target_name = target
    
    for col in cat_cols:
        # Calculate mean of target per category
        grouped = df_with_target.group_by(col).agg(pl.col(target_name).mean().alias('mean_target'))
        # Calculate WoE
        grouped = grouped.with_columns(
            (np.log((pl.col('mean_target') + 1e-6) / (1 - pl.col('mean_target') + 1e-6))).alias('woe')
        )
        # Map WoE back to original dataframe
        df = df.join(grouped.select([col, 'woe']), on=col, how='left')
        df = df.drop(col).rename({'woe': col})
    return df


def process_data(df, target_col, options):
    """
    Process data according to specified options
    
    Args:
        df: polars DataFrame
        target_col: name of target column
        options: dict of processing options
    
    Returns:
        Processed DataFrame
    """
    # Separate target if it exists
    if target_col in df.columns:
        target = df[target_col]
        df_features = df.drop(target_col)
    else:
        target = None
        df_features = df.clone()
    
    # Impute missing values
    num_cols = [col for col in df_features.columns if df_features[col].dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]]
    cat_cols = [col for col in df_features.columns if df_features[col].dtype in [pl.Utf8, pl.Categorical]]
    
    if len(num_cols) > 0:
        for col in num_cols:
            median_val = df_features[col].median()
            df_features = df_features.with_columns(pl.col(col).fill_null(median_val))
    
    if len(cat_cols) > 0:
        for col in cat_cols:
            mode_val = df_features[col].mode().first()
            df_features = df_features.with_columns(pl.col(col).fill_null(mode_val))
    
    # Run transformations
    if options.get("num_poly"):
        df_features = add_polynomial_features(df_features)
        # Update numeric columns after polynomial features
        num_cols = [col for col in df_features.columns if df_features[col].dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]]
    
    if options.get("trans_cat_dt") and target is not None:
        if len(cat_cols) > 0:
            df_features = decision_tree_discretize(df_features, target.to_numpy(), cat_cols)
    
    if options.get("trans_num_dt") and target is not None:
        df_features = decision_tree_discretize(df_features, target.to_numpy(), num_cols)
    
    if options.get("trans_num_ef"):
        df_features = equal_frequency_binning(df_features, num_cols)
    
    if options.get("trans_num_ew"):
        df_features = equal_width_binning(df_features, num_cols)
    
    if options.get("repr_dummy"):
        df_features = dummy_encode(df_features)
    
    if options.get("repr_woe") and target is not None:
        df_features = woe_encode(df_features, target)
    
    if options.get("drop_cat"):
        cat_cols_current = [col for col in df_features.columns if df_features[col].dtype in [pl.Utf8, pl.Categorical]]
        df_features = df_features.drop(cat_cols_current)
    
    # Add target back if it exists
    if target is not None:
        df_features = df_features.with_columns(target.alias(target_col))
    
    return df_features


def train_and_evaluate(df, target_col, features, selected_models, metric_name, test_size=0.2, random_state=42, custom_params=None):
    """
    Train models and evaluate them
    
    Args:
        df: processed polars DataFrame
        target_col: name of target column
        features: list of feature names to use
        selected_models: list of model names to train
        metric_name: name of metric to use for evaluation
        test_size: proportion of test set
        random_state: random state for reproducibility
        custom_params: dict of custom parameters per model {model_name: {param: value}}
    
    Returns:
        dict with results and best model info
    """
    X = df.select(features).to_numpy()
    y = df[target_col].to_numpy()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    results = {}
    custom_params = custom_params or {}
    
    for model_name in selected_models:
        try:
            # Get base model
            model = MODELS[model_name]
            
            # Apply custom parameters if provided
            if model_name in custom_params:
                try:
                    model.set_params(**custom_params[model_name])
                except Exception as param_error:
                    print(f"Warning: Could not set custom params for {model_name}: {param_error}")
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)
            score = METRICS[metric_name](y_test, y_pred, y_prob)
            results[model_name] = float(score)
        except Exception as e:
            results[model_name] = f"Error: {str(e)}"
    
    # Determine best model
    valid_results = {k: v for k, v in results.items() if isinstance(v, (int, float))}
    
    if valid_results:
        if metric_name == "Log Loss":
            best_model = min(valid_results, key=valid_results.get)
        else:
            best_model = max(valid_results, key=valid_results.get)
        best_score = valid_results[best_model]
    else:
        best_model = None
        best_score = None
    
    return {
        'results': results,
        'best_model': best_model,
        'best_score': best_score
    }

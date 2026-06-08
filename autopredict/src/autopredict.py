# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ============== STATE INITIALIZATION ==============
if "step" not in st.session_state:
    st.session_state.step = 1
if "data" not in st.session_state:
    st.session_state.data = None
if "target_col" not in st.session_state:
    st.session_state.target_col = None
if "process_options" not in st.session_state:
    st.session_state.process_options = {}
if "features" not in st.session_state:
    st.session_state.features = None
if "model_name" not in st.session_state:
    st.session_state.model_name = None
if "metric_name" not in st.session_state:
    st.session_state.metric_name = None

# ============== HELPER FUNCTIONS ==============
def next_step():
    st.session_state.step += 1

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

def process_data(df, target, options):
    # Impute missing values
    num_cols = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(exclude=np.number).columns
    
    if len(num_cols) > 0:
        num_imputer = SimpleImputer(strategy="median")
        df[num_cols] = num_imputer.fit_transform(df[num_cols])
    
    if len(cat_cols) > 0:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
    
    # Now run transformations
    if options.get("num_poly"):
        df = add_polynomial_features(df)
    if options.get("trans_cat_dt"):
        if len(cat_cols) > 0:
            df = decision_tree_discretize(df, df[target], cat_cols)
    if options.get("trans_num_dt"):
        df = decision_tree_discretize(df, df[target], num_cols)
    if options.get("trans_num_ef"):
        df = equal_frequency_binning(df, num_cols)
    if options.get("trans_num_ew"):
        df = equal_width_binning(df, num_cols)
    if options.get("repr_dummy"):
        df = dummy_encode(df)
    if options.get("repr_woe"):
        df = woe_encode(df, target)
    if options.get("drop_cat"):
        df = df.drop(columns=cat_cols)
    
    return df

# ============== MODELS & METRICS ==============
MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=500),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "GradientBoosting": GradientBoostingClassifier(),
    "XGB": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    "LGBM": LGBMClassifier(),
    "SVC": SVC(probability=True)
}

METRICS = {
    "F1 Score": lambda y_true, y_pred, y_prob: f1_score(y_true, y_pred),
    "ROC AUC": lambda y_true, y_pred, y_prob: roc_auc_score(y_true, y_prob[:, 1]),
    "Log Loss": lambda y_true, y_pred, y_prob: log_loss(y_true, y_prob)
}

# ============== UI FLOW ==============
st.title("🔍 Automated ML Pipeline Wizard")

# Step 1: Upload
if st.session_state.step == 1:
    file = st.file_uploader("📂 Upload CSV file", type=["csv"])
    if file:
        st.session_state.data = pd.read_csv(file)
        st.write(st.session_state.data.head())
        st.button("Next ➡", on_click=next_step)

# Step 2: Target column
elif st.session_state.step == 2:
    st.subheader("🎯 Select Target Column")
    st.session_state.target_col = st.selectbox("Target Column", options=st.session_state.data.columns)
    st.button("Next ➡", on_click=next_step)

# Step 3: Processing options
elif st.session_state.step == 3:
    st.subheader("🧹 Data Cleaning & Processing")
    auto_process = st.checkbox("Auto processing", value=True)
    if not auto_process:
        st.session_state.process_options["num_poly"] = st.checkbox("Add polynomial features")
        st.session_state.process_options["trans_cat_dt"] = st.checkbox("Categorical remapping (DT)")
        st.session_state.process_options["trans_num_dt"] = st.checkbox("Discretize numeric (DT)")
        st.session_state.process_options["trans_num_ef"] = st.checkbox("Discretize numeric (Equal freq)")
        st.session_state.process_options["trans_num_ew"] = st.checkbox("Discretize numeric (Equal width)")
        st.session_state.process_options["repr_dummy"] = st.checkbox("Dummy coding", value=True)
        st.session_state.process_options["repr_woe"] = st.checkbox("Weight-of-Evidence")
        st.session_state.process_options["drop_cat"] = st.checkbox("Drop categorical vars", value=True)
    else:
        st.session_state.process_options = {
            "num_poly": False,
            "trans_cat_dt": True,
            "trans_num_dt": False,
            "trans_num_ef": False,
            "trans_num_ew": False,
            "repr_dummy": True,
            "repr_woe": False,
            "drop_cat": True
        }
    st.button("Next ➡", on_click=next_step)

# Step 4: Feature selection
elif st.session_state.step == 4:
    processed = process_data(st.session_state.data.copy(), st.session_state.target_col, st.session_state.process_options)
    st.session_state.features = st.multiselect("Select features", options=processed.columns, default=processed.columns.tolist())
    st.button("Next ➡", on_click=next_step)

# Step 5: Model selection
elif st.session_state.step == 5:
    st.subheader("🤖 Select Models to Run")

    all_models = list(MODELS.keys())
    selected_models = st.multiselect(
        "Choose one or more models", 
        options=all_models, 
        default=all_models
    )
    st.session_state.selected_models = selected_models

    st.button("Next ➡", on_click=next_step)

# Step 6: Metric selection & results
elif st.session_state.step == 6:
    st.session_state.metric_name = st.selectbox("Choose metric", options=list(METRICS.keys()))
    if st.button("🚀 Run Models"):
        processed = process_data(st.session_state.data.copy(), st.session_state.target_col, st.session_state.process_options)
        X = processed[st.session_state.features]
        y = processed[st.session_state.target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        results = {}
        model_list = st.session_state.selected_models

        for m in model_list:
            model = MODELS[m]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)
            score = METRICS[st.session_state.metric_name](y_test, y_pred, y_prob)
            results[m] = score

        st.write("📊 Results:", results)
        best_model = max(results, key=results.get) if st.session_state.metric_name != "Log Loss" else min(results, key=results.get)
        st.success(f"🏆 Best model: {best_model} ({results[best_model]:.4f})")

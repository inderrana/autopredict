# Automated ML Pipeline - Django Version

A Django web application for automated machine learning pipelines. Upload your CSV dataset, select processing options, choose models, and get predictions with an easy-to-use interface.

## Features

- 📂 CSV file upload and validation
- 🎯 Interactive target column selection
- 🧹 Automated data cleaning and preprocessing
- ⚙️ Customizable feature engineering options
- 🤖 Multiple ML model support (Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, SVM)
- 📊 Model evaluation with multiple metrics (F1 Score, ROC AUC, Log Loss)
- 💾 Experiment tracking and history

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
- Windows:
```bash
venv\Scripts\activate
```
- Linux/Mac:
```bash
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r src/requirements.txt
```

4. Run migrations:
```bash
python manage.py migrate
```

5. Create a superuser (optional, for admin access):
```bash
python manage.py createsuperuser
```

## Usage

1. Start the development server:
```bash
python manage.py runserver
```

2. Open your browser and navigate to:
```
http://127.0.0.1:8000
```

3. Follow the 6-step wizard:
   - **Step 1:** Upload your CSV file
   - **Step 2:** Select the target column
   - **Step 3:** Configure data processing options
   - **Step 4:** Select features for training
   - **Step 5:** Choose ML models to train
   - **Step 6:** Select evaluation metric and view results

## Project Structure

```
autopredict/
├── manage.py                    # Django management script
├── autopredict_project/         # Project configuration
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── predictor/                   # Main application
│   ├── models.py               # Database models
│   ├── views.py                # View functions
│   ├── forms.py                # Form definitions
│   ├── ml_utils.py             # ML processing utilities
│   ├── urls.py                 # URL routing
│   └── templates/              # HTML templates
│       └── predictor/
│           ├── base.html
│           ├── step1_upload.html
│           ├── step2_target.html
│           ├── step3_processing.html
│           ├── step4_features.html
│           ├── step5_models.html
│           └── step6_results.html
├── media/                      # Uploaded files
└── src/
    └── requirements.txt        # Python dependencies
```

## Technologies Used

- **Backend:** Django 4.2
- **Frontend:** Bootstrap 5, Bootstrap Icons
- **ML Libraries:** scikit-learn, XGBoost, LightGBM
- **Data Processing:** Polars, NumPy

## Migration from Streamlit

This project has been converted from a Streamlit application to Django. The original Streamlit code can be found in `src/autopredict.py` for reference.

## License

MIT License
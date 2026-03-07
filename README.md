# Le prédicteur

A Django web application for automating machine learning pipelines. Upload a CSV dataset, configure preprocessing and feature engineering, train multiple models side-by-side, compare results, and save the best model — all through a browser-based wizard.

## Features

- 7-step ML pipeline wizard (upload, target, preprocessing, features, train/test split, model selection, results)
- Real-time upload progress bar and animated training progress
- Project management to organise experiments
- Save trained models and run predictions on new data via the Predict page
- Home dashboard with KPIs (projects, experiments, saved models)
- Local username/password authentication
- Google, Microsoft, and GitHub OAuth support (optional)

## Requirements

- Python 3.8+
- Conda or virtualenv

## Setup

```bash
# 1. Clone and enter the repo
cd autopredict

# 2. Create and activate a conda environment
conda create -n autopredict python=3.11
conda activate autopredict

# 3. Install dependencies
pip install -r requirements.txt

# 4. Apply migrations
python manage.py migrate

# 5. Create an admin user
python manage.py createsuperuser

# 6. Start the server
python manage.py runserver
```

Open `http://127.0.0.1:8000/` and log in.

## Environment variables (optional)

Copy `.env.example` to `.env` to configure OAuth providers:

| Variable | Description |
|---|---|
| `SECRET_KEY` | Django secret key |
| `DEBUG` | Set to `False` in production |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID |
| `GOOGLE_SECRET` | Google OAuth secret |
| `MICROSOFT_CLIENT_ID` | Microsoft Entra ID client ID |
| `MICROSOFT_SECRET` | Microsoft Entra ID secret |
| `MICROSOFT_TENANT` | Azure tenant ID (`common` or specific tenant) |
| `GITHUB_CLIENT_ID` | GitHub OAuth App client ID |
| `GITHUB_SECRET` | GitHub OAuth App secret |
| `DEFAULT_FROM_EMAIL` | Sender address for system emails |

OAuth callback URIs to register with each provider:
- Google: `http://127.0.0.1:8000/accounts/google/login/callback/`
- Microsoft: `http://127.0.0.1:8000/accounts/microsoft/login/callback/`
- GitHub: `http://127.0.0.1:8000/accounts/github/login/callback/`

Credentials can also be configured via the Django admin at `/admin/`.

## Project structure

```
autopredict/
├── autopredict_project/    # Django project settings and URLs
├── ml_pipeline/            # Main app
│   ├── models.py           # Dataset, MLExperiment, Project, SavedModel
│   ├── views_spa.py        # Pipeline wizard view
│   ├── views_projects.py   # Home, project CRUD, predict
│   ├── ml_utils.py         # Data processing and model training
│   ├── forms.py
│   ├── urls.py
│   └── admin.py
├── templates/
│   └── ml_pipeline/
│       ├── home.html
│       ├── pipeline_spa.html
│       ├── predict.html
│       ├── projects.html
│       └── ...
├── manage.py
└── requirements.txt
```

## Pipeline steps

1. Upload CSV or select a saved dataset
2. Select the target (label) column
3. Configure preprocessing options
4. Select feature columns
5. Configure train/test split
6. Select models to train (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVC, Decision Tree)
7. View results, download model or results, save model to a project

## Admin

`http://127.0.0.1:8000/admin/`

## Technologies

- Django 5 — web framework
- django-allauth — authentication (local + social)
- scikit-learn, XGBoost, LightGBM — model training
- pandas, NumPy — data processing
- Bootstrap 5, Chart.js — frontend

## License

MIT

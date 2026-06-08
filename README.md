# AutoPredict - Automated Machine Learning Platform

🤖 **AutoPredict** is a modern, fully-automated machine learning platform built with Django that makes building and deploying ML models effortless. No coding required!

## 🌟 Features

### Core Functionality
- **📊 Smart Data Processing**: Automatic handling of missing values, categorical encoding, and feature scaling
- **🤖 Multi-Model Training**: Train 7+ models simultaneously (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVC)
- **📈 Performance Metrics**: Evaluate with accuracy, precision, recall, F1-score, and ROC-AUC
- **⚡ Hyperparameter Tuning**: Grid Search and Randomized Search CV for optimal parameters
- **💾 Model Persistence**: Save and download trained models for deployment
- **🎯 Intuitive 6-Step Wizard**: Simple workflow from data upload to trained models

### UI/UX
- **🎨 Modern Design**: Clean indigo/teal gradient theme with Inter font
- **📱 Responsive**: Bootstrap 5 responsive layout
- **⚡ Real-time Progress**: AJAX-based training with progress indicators
- **🏠 Dashboard**: User-friendly home page with statistics and recent experiments

### User Management
- **🔐 Authentication**: Secure login/register system
- **👤 User Profiles**: View all experiments, statistics, and saved models
- **🔒 Remember Me**: Optional extended session for convenience
- **📊 Experiment Tracking**: Complete history of all ML experiments per user

### Admin Panel
- **⚙️ Customized Admin**: Beautiful Django admin with formatted displays
- **📊 Rich Data Views**: Formatted experiment results, parameters, and statistics
- **🔍 Advanced Filtering**: Search and filter by user, model, date, tuning status
- **📈 Visual Statistics**: Color-coded statuses and formatted metrics

## 🚀 Tech Stack

- **Backend**: Django 5.2.7
- **Data Processing**: Polars 1.36.1 (high-performance DataFrames)
- **ML Libraries**: scikit-learn, XGBoost 3.1.2, LightGBM 4.6.0
- **Frontend**: Bootstrap 5, vanilla JavaScript
- **Database**: SQLite (can be swapped for PostgreSQL/MySQL)

## 📦 Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd autopredict
```

2. **Install dependencies**
```bash
pip install -r src/requirements.txt
```

3. **Run migrations**
```bash
cd autopredict
python manage.py migrate
```

4. **Create admin user** (optional)
```bash
python manage.py createsuperuser
```

5. **Start the server**
```bash
python manage.py runserver
```

6. **Access the application**
- Main app: http://127.0.0.1:8000/
- Admin panel: http://127.0.0.1:8000/admin/

## 📖 Usage Guide

### For Users

1. **Register/Login**: Create account or sign in
2. **Upload Data**: Navigate to "New Experiment" and upload CSV file
3. **Select Target**: Choose your prediction target column
4. **Configure Processing**: Set options for missing values, encoding, binning
5. **Select Features**: Choose which features to include in training
6. **Choose Models & Metrics**: Select ML models and evaluation metric
7. **Train & Evaluate**: View results, compare models, optionally enable hyperparameter tuning
8. **Save Models**: Download trained models for deployment

### For Administrators

1. **Access Admin Panel**: Navigate to `/admin/` and login with superuser credentials
2. **View Experiments**: See all user experiments with detailed results
3. **Monitor Usage**: Track user activity, popular models, and system statistics
4. **Manage Users**: Create, edit, or delete user accounts
5. **Export Data**: Use Django's built-in export functionality

## 🎯 6-Step ML Wizard

1. **Step 1 - Upload Dataset**: Upload your CSV file with progress bar
2. **Step 2 - Select Target**: Choose your prediction target column
3. **Step 3 - Data Processing**: Configure preprocessing options
   - Handle missing values (mean, median, mode, drop)
   - Encode categorical variables (one-hot, label encoding)
   - Bin numerical features (equal width, equal frequency)
   - Scale features (standardization, min-max normalization)
4. **Step 4 - Feature Selection**: Select which features to include
5. **Step 5 - Model & Metric Selection**: Choose models and evaluation metric
   - Optional: Enable hyperparameter tuning (grid/random search)
6. **Step 6 - Results**: View comprehensive results with ability to save models

## 🔧 Configuration

### Hyperparameter Tuning

Enable tuning in Step 5 or 6. Supports:
- **Grid Search**: Exhaustive search over parameter grid (slower, thorough)
- **Random Search**: Random sampling of parameters (faster, good enough)

Pre-configured parameter grids for all 7 models are in `predictor/tuning_utils.py`.

### Model Saving

Models are saved as pickle files in `media/saved_models/`. Download via:
- Profile page for each experiment
- Admin panel

### Session Configuration

Sessions are configured in `settings.py`:
- Browser-only sessions (default)
- 2-week sessions (with "Remember Me" checked)

## 📊 Sample Datasets

Test the platform with these sample datasets:
- Iris dataset (classification)
- Titanic dataset (binary classification)
- Wine quality dataset (regression/classification)

## 🧪 Testing

Run the test suite:
```bash
python manage.py test
```

Currently: **25 passing tests** covering models, views, forms, ML utilities, and integration scenarios.

## 🎨 Branding & Colors

**Primary Palette:**
- Primary: #6366f1 (Indigo)
- Primary Dark: #4f46e5 (Indigo 600)
- Secondary: #14b8a6 (Teal)
- Success: #10b981 (Green)
- Info: #3b82f6 (Blue)

**Typography:**
- Font: Inter (Google Fonts)
- Weights: 400, 500, 600, 700

## 📁 Project Structure

```
autopredict/
├── autopredict_project/      # Django project settings
│   ├── settings.py
│   └── urls.py
├── predictor/                 # Main application
│   ├── models.py             # Database models
│   ├── views.py              # View logic
│   ├── forms.py              # Django forms
│   ├── auth_forms.py         # Authentication forms
│   ├── ml_utils.py           # ML training & evaluation
│   ├── tuning_utils.py       # Hyperparameter tuning
│   ├── admin.py              # Admin panel config
│   ├── urls.py               # URL routing
│   ├── tests.py              # Unit tests
│   └── templates/
│       └── predictor/
│           ├── landing.html  # Landing page
│           ├── home.html     # Dashboard
│           ├── profile.html  # User profile
│           ├── login.html    # Login page
│           ├── register.html # Registration
│           ├── base.html     # Base template
│           └── step[1-6]_*.html  # Wizard steps
├── media/                    # User uploads
│   ├── datasets/            # Uploaded CSV files
│   └── saved_models/        # Saved ML models
├── manage.py
└── README.md
```

## 🔒 Security Notes

- CSRF protection enabled
- User authentication required for all ML operations
- Session security with configurable expiry
- File upload validation
- SQL injection protection via Django ORM

## 🚀 Deployment

For production deployment:

1. Set `DEBUG = False` in `settings.py`
2. Configure `ALLOWED_HOSTS`
3. Use PostgreSQL/MySQL instead of SQLite
4. Configure static files with WhiteNoise or CDN
5. Use Gunicorn/uWSGI as WSGI server
6. Set up HTTPS with Let's Encrypt
7. Configure email backend for user notifications

Example with Gunicorn:
```bash
gunicorn autopredict_project.wsgi:application --bind 0.0.0.0:8000
```

## 📝 License

MIT License - Feel free to use this project for personal or commercial purposes.

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## 📞 Support

For issues or questions:
- Open an issue on GitHub
- Check existing documentation
- Review test cases for examples

## 🎉 Acknowledgments

Built with:
- Django Web Framework
- Polars DataFrame Library
- scikit-learn Machine Learning Library
- Bootstrap CSS Framework
- XGBoost & LightGBM Gradient Boosting Libraries

---

**Made with ❤️ for automated machine learning**

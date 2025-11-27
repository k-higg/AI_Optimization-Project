# Air Quality and Environmental Forecasting with XGBoost

This project provides a predictive modeling pipeline for environmental and health-related metrics using historical data. It leverages **XGBoost** regression models to forecast temperature (`temp`), particulate matter (`pm2.5`), and a health risk score (`healthRiskScore`). The pipeline includes feature engineering, lagged variables, time features, model training, hyperparameter optimization, regularization, bagging ensembles, and evaluation.

## Table of Contents

- [Project Overview](#project-overview)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [Modeling Pipeline](#modeling-pipeline)
- [Outputs](#outputs)
- [License](#license)

---

## Project Overview

This project is designed to:

1. **Prepare and preprocess time-series environmental data** including temperature, air quality, and related metrics.
2. **Generate time-based and lag features** to capture temporal dependencies.
3. **Train multiple XGBoost models** for predicting temperature, PM2.5, and health risk scores.
4. **Perform model optimization and regularization**.
5. **Apply bagging ensemble methods** to improve model robustness.
6. **Evaluate and store predictions and metrics** for analysis.

---

## Data

The pipeline expects a CSV dataset named `dataset.csv` located in the `./resources/` directory.

### Required Columns

- `datetimeEpoch`: Epoch timestamp of each record (required)
- `temp`, `tempmax`, `tempmin`, `feelslike`, `dew`, `windgust`, `windspeed`, `pressure`, `cloudcover`, `solarradiation`, `solarenergy`, `uvindex` (optional numeric features)
- `pm2.5`, `no2`, `co2` (air quality metrics)
- `healthRiskScore` (target variable)
- `isWeekend` (optional, converted to binary)

Other columns such as `description`, `sunriseEpoch`, `sunsetEpoch` are dropped automatically.

---

## Installation

```bash
# Clone the repository
git clone <repo_url>
cd <repo_folder>

# Create and activate a virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

Dependencies include:

    pandas

    numpy

    scikit-learn

    xgboost

    joblib

Usage

Run the main pipeline with:

python main.py

The script will:

    Load and preprocess the dataset.

    Generate time features and lag features.

    Split the data into training, validation, and test sets.

    Train baseline XGBoost models for temp, pm2.5, and healthRiskScore.

    Apply regularization, hyperparameter optimization, and bagging ensemble models.

    Evaluate performance using RMSE and MAPE metrics.

    Save models and artifacts.

Features

    Time-based features: day, weekOfYear, month, dayOfWeek

    Lag features: previous 1, 2, 3, 6, 24-hour values, rolling mean, rolling std

    Target variables: temp, pm2.5, healthRiskScore

    Modeling options: baseline, regularized, optimized, ensemble

Modeling Pipeline

    Data Import & Preparation

        Load CSV

        Convert timestamps

        Encode categorical flags

        Drop irrelevant columns

    Feature Engineering

        Time features: day, week, month

        Lag features for time-series forecasting

    Train/Test Split

        80/20 split for training and testing

        10% of training used as validation

    Model Training

        Baseline XGBoost regression

        Regularized XGBoost

        Hyperparameter optimization

        Bagging ensemble

    Evaluation Metrics

        RMSE (Root Mean Squared Error)

        MAPE (Mean Absolute Percentage Error)

Outputs

All artifacts are saved in the ./artifacts/ folder:

    Trained models:

        model_temp.model

        model_pm2_5.xgb

        model_healthrisk.xgb

        Regularized and optimized versions included

    Test predictions: test_predictions.csv

    Evaluation metrics: metrics.csv

    Model comparison: eval_results.csv

# Pearls AQI Predictor

An end-to-end machine learning system for forecasting Air Quality Index (AQI) for the next 72 hours.

## Project Objective

Build an automated AQI prediction service that:

- Fetches weather and air-quality data from external APIs
- Generates time-based and pollution-related features
- Stores features in a feature store
- Backfills historical training data
- Trains and evaluates multiple forecasting models
- Registers the best model
- Generates 72-hour AQI forecasts
- Provides model explanations using SHAP
- Displays current and forecasted AQI through a Streamlit dashboard
- Automates feature and training pipelines using GitHub Actions

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SARIMAX
- PyTorch
- SHAP
- Hopsworks
- Streamlit
- GitHub Actions

## Development Environment

- Windows
- VS Code
- Python virtual environment (`.venv`)
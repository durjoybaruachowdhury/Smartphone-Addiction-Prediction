
# Smartphone Addiction Prediction

An explainable machine learning application that predicts smartphone addiction based on smartphone usage patterns and lifestyle information.

## Project Overview

This project uses machine learning algorithms to classify individuals as addicted or not addicted based on 12 input features.

## Dataset

Kaggle Playground Series - Season 6, Episode 8.

## Machine Learning Models

1. Logistic Regression
2. Random Forest
3. XGBoost
4. Optimized XGBoost

## Final Model

Optimized XGBoost Classifier.

## Model Performance

| Metric | Validation | Testing |
|---|---:|---:|
| ROC AUC | 0.9611 | 0.9600 |
| Accuracy | 89.77% | 89.68% |
| Precision | 92.43% | 92.34% |
| Recall | 93.21% | 93.19% |
| F1 Score | 92.82% | 92.76% |

## Application Features

- Interactive user input form
- Smartphone addiction prediction
- Prediction probability
- Individual SHAP explanations

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## Disclaimer

This application is developed for academic and educational purposes. It is not a medical diagnostic tool.

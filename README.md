# Disease Prediction System

A robust machine learning pipeline for predicting diseases based on patient health metrics. This project was built from scratch and includes comprehensive data preprocessing, exploratory data analysis, and multi-model machine learning evaluation.

## Features & Modular Structure

The project is structured into modular Python scripts for maintainability and scalability:

- **`main.py`**: The central orchestrator that runs the entire pipeline end-to-end.
- **`src/data_preprocessing.py`**: Handles importing the raw data, missing value imputation, complex categorical encoding (including MultiLabel binarization for symptoms), and feature scaling using `StandardScaler`.
- **`src/eda.py`**: Conducts exploratory data analysis, generating key visualizations such as feature correlation heatmaps, age vs. disease distribution, and symptom frequency charts.
- **`src/model_training.py`**: Implements 5 classification algorithms: Logistic Regression, Decision Tree, Random Forest, Naive Bayes, and Support Vector Machine (SVM). Performs train-test splitting, evaluates models with multi-class metrics, and outputs the performance summary.

## Installation Guide

1. Ensure you have Python 3 installed.
2. Install the required dependencies using `pip`:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Place your raw `healthcare_data.csv` in the root directory.

## Usage

To execute the entire pipeline, simply run:
```bash
python main.py
```
This script will output the preprocessing status, evaluation metrics for all 5 models, and identify the best-performing algorithm. It will also generate insightful plots in the `artifacts/` folder.

## Performance Metrics Interpretation

The system evaluates models based on the following standard metrics:
- **Accuracy**: The overall percentage of correctly predicted disease classes.
- **Precision**: The proportion of positive identifications that were actually correct. High precision indicates a low false positive rate.
- **Recall**: The proportion of actual positives that were correctly identified. High recall ensures fewer false negatives.
- **F1-Score**: The harmonic mean of Precision and Recall, providing a balance between the two.

Given the initial dataset size, some algorithms (like Logistic Regression and Random Forest) may achieve perfect scores. The final summary table automatically highlights the most balanced and optimal model, producing a Confusion Matrix image specific to its predictions.

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df, X_preprocessed):
    # Ensure artifacts directory exists
    os.makedirs('artifacts', exist_ok=True)
    
    # 1. Correlation Matrix Heatmap
    # We use the preprocessed X because we need numerical values for correlation
    plt.figure(figsize=(12, 10))
    corr_matrix = X_preprocessed.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('artifacts/correlation_matrix.png')
    plt.close()
    
    # 2. Age vs Disease
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='Disease', y='Age', data=df, palette='Set2')
    plt.title('Age Distribution by Disease')
    plt.tight_layout()
    plt.savefig('artifacts/age_vs_disease.png')
    plt.close()
    
    # 3. Symptoms count
    plt.figure(figsize=(10, 6))
    # Flatten symptoms
    all_symptoms = [s for symptoms_list in df['Symptoms'].apply(lambda x: x.split(';')) for s in symptoms_list]
    symptoms_series = pd.Series(all_symptoms)
    sns.countplot(y=symptoms_series, order=symptoms_series.value_counts().index, palette='viridis')
    plt.title('Frequency of Symptoms')
    plt.xlabel('Count')
    plt.ylabel('Symptom')
    plt.tight_layout()
    plt.savefig('artifacts/symptoms_distribution.png')
    plt.close()

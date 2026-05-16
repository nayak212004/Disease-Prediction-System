from src.data_preprocessing import load_and_preprocess_data
from src.eda import perform_eda
from src.model_training import train_and_evaluate

def main():
    filepath = 'healthcare_data.csv'
    
    print("1. Loading and Preprocessing Data...")
    X_preprocessed, y_encoded, target_classes, df_raw = load_and_preprocess_data(filepath)
    print(f"Data shape after preprocessing: {X_preprocessed.shape}")
    
    print("\n2. Performing Exploratory Data Analysis...")
    perform_eda(df_raw, X_preprocessed)
    print("EDA completed. Artifacts saved in 'artifacts/' directory.")
    
    print("\n3. Training and Evaluating Models...")
    results_df, best_model_name = train_and_evaluate(X_preprocessed, y_encoded, target_classes)
    
    print("\n=== Model Performance Summary ===")
    try:
        print(results_df.to_markdown(index=False))
    except ImportError:
        print(results_df.to_string(index=False))
    
    print(f"\nBest Model: {best_model_name}")
    print("Confusion matrix for the best model saved in 'artifacts/' directory.")
    print("\nPipeline execution completed successfully.")

if __name__ == "__main__":
    main()

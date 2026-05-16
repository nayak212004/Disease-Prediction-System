import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.preprocessing import MultiLabelBinarizer

def load_and_preprocess_data(filepath):
    # Read the dataset
    df = pd.read_csv(filepath)
    
    # Drop irrelevant features
    if 'Patient_ID' in df.columns:
        df = df.drop('Patient_ID', axis=1)
        
    # Handle missing values (simple dropna for this small dataset)
    df = df.dropna()
    
    # Separate features and target
    X = df.drop('Disease', axis=1)
    y = df['Disease']
    
    # Encode 'Disease' target
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    
    # Encode Categorical variables
    # 1. Handle Symptoms (MultiLabelBinarizer)
    # Symptoms are separated by ';'
    X['Symptoms'] = X['Symptoms'].apply(lambda x: x.split(';'))
    mlb = MultiLabelBinarizer()
    symptoms_encoded = pd.DataFrame(mlb.fit_transform(X['Symptoms']), columns=mlb.classes_, index=X.index)
    X = pd.concat([X.drop('Symptoms', axis=1), symptoms_encoded], axis=1)
    
    # 2. Encode binary/ordinal categorical features
    # Gender, Blood_Pressure, Sugar_Level, Cholesterol, Medical_History
    cat_cols = ['Gender', 'Blood_Pressure', 'Sugar_Level', 'Cholesterol', 'Medical_History']
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
        
    # Scale numerical features
    # Numerical: Age. We also scale encoded ordinals (Blood_Pressure, Sugar_Level, Cholesterol) as requested
    num_cols = ['Age', 'Blood_Pressure', 'Sugar_Level', 'Cholesterol']
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    return X, y_encoded, le_target.classes_, df

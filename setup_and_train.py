import os
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import gdown
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

def download_data():
    folder_id = '1OVKUNsOYFbczju7z836PrDnS5kL0WeAd'
    url = f'https://drive.google.com/drive/folders/{folder_id}'
    print("Downloading dataset from Google Drive...")
    # Downloading folder using gdown
    gdown.download_folder(url, quiet=False, use_cookies=False)
    
    # Check if files downloaded
    if os.path.exists('NeuroWell/train.csv') and os.path.exists('NeuroWell/test.csv'):
        return 'NeuroWell/train.csv', 'NeuroWell/test.csv'
    elif os.path.exists('train.csv') and os.path.exists('test.csv'):
        return 'train.csv', 'test.csv'
    else:
        print("Could not find downloaded CSV files. Please check Google Drive permissions or place train.csv/test.csv manually.")
        return None, None

def compute_tenure(df, date_col='Date of Joining', ref_date=None):
    df[date_col + '_dt'] = pd.to_datetime(df[date_col], errors='coerce')
    if ref_date is None:
        ref_date = pd.Timestamp.today()
    df['tenure_years'] = (ref_date - df[date_col + '_dt']).dt.days / 365.25
    df['doj_missing'] = df[date_col + '_dt'].isnull()
    return df

def main():
    train_file, test_file = download_data()
    if not train_file:
        return
        
    print("Loading data...")
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    train = train_df.copy()
    test = test_df.copy()
    
    print("Preprocessing data...")
    for col in ['Resource Allocation', 'Mental Fatigue Score']:
        train[col + '_missing'] = train[col].isnull()
        test[col + '_missing']  = test[col].isnull()
        
    train_with_target = train[train['Burn Rate'].notnull()].reset_index(drop=True)
    
    ref_date = pd.Timestamp.today()
    train_with_target = compute_tenure(train_with_target, ref_date=ref_date)
    test = compute_tenure(test, ref_date=ref_date)
    
    id_col = 'Employee ID'
    target_col = 'Burn Rate'
    categorical_cols = ['Gender', 'Company Type', 'WFH Setup Available']
    numeric_cols = [
        'Designation', 'Resource Allocation', 'Mental Fatigue Score', 'tenure_years',
        'Resource Allocation_missing', 'Mental Fatigue Score_missing', 'doj_missing'
    ]
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )
    
    X_train_raw = train_with_target.drop(columns=[id_col, 'Date of Joining', 'Date of Joining_dt', target_col], errors='ignore')
    y_train = train_with_target[target_col].astype(float).reset_index(drop=True)
    
    print("Fitting preprocessor...")
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    
    encoded_cat_cols = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols).tolist()
    final_feature_names = numeric_cols + encoded_cat_cols
    X_train_df = pd.DataFrame(X_train_transformed, columns=final_feature_names, index=train_with_target.index)
    
    print("Training best model (Gradient Boosting)...")
    best_model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    best_model.fit(X_train_df, y_train)
    
    print("Saving artifacts...")
    joblib.dump(preprocessor, "neuro_preprocessor_pipeline.pkl")
    joblib.dump(best_model, "best_model_gradient_boosting.pkl")
    
    print("Model and preprocessor saved successfully!")

if __name__ == "__main__":
    main()

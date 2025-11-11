"""
Data Preprocessing Module
This module handles data loading, cleaning, and initial preprocessing for the churn prediction project.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath='data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    """Load the raw dataset"""
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        print("Please download the dataset from Kaggle and place it in data/raw/")
        return None

def clean_data(df):
    """Clean the dataset by handling missing values and data type issues"""
    df_clean = df.copy()

    # Convert TotalCharges to numeric (contains empty strings)
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')

    # Fill missing TotalCharges with 0 (new customers with no charges yet)
    df_clean['TotalCharges'].fillna(0, inplace=True)

    # Remove customerID as it's not useful for prediction
    if 'customerID' in df_clean.columns:
        df_clean.drop('customerID', axis=1, inplace=True)

    # Convert SeniorCitizen to string for consistency
    df_clean['SeniorCitizen'] = df_clean['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

    # Convert target variable to binary
    df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})

    print(f"✓ Data cleaned: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    print(f"✓ Missing values: {df_clean.isnull().sum().sum()}")

    return df_clean

def get_feature_types(df):
    """Identify numerical and categorical features"""
    # Exclude target variable
    features = df.columns.drop('Churn')

    numerical_features = df[features].select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = df[features].select_dtypes(include=['object']).columns.tolist()

    print(f"\n✓ Feature Analysis:")
    print(f"  - Numerical features: {len(numerical_features)}")
    print(f"  - Categorical features: {len(categorical_features)}")

    return numerical_features, categorical_features

def save_processed_data(df, filepath='data/processed/cleaned_data.csv'):
    """Save the cleaned dataset"""
    df.to_csv(filepath, index=False)
    print(f"\n✓ Processed data saved to {filepath}")

def main():
    """Main execution function"""
    print("="*60)
    print("DATA PREPROCESSING PIPELINE")
    print("="*60)

    # Load data
    df = load_data()
    if df is None:
        return

    # Display basic info
    print(f"\nDataset Preview:")
    print(df.head())
    print(f"\nChurn Distribution:")
    print(df['Churn'].value_counts(normalize=True))

    # Clean data
    df_clean = clean_data(df)

    # Get feature types
    numerical_features, categorical_features = get_feature_types(df_clean)

    # Save processed data
    save_processed_data(df_clean)

    print("\n" + "="*60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()

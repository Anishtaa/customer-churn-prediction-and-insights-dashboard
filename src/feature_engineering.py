"""
Feature Engineering Module
This module handles feature creation, encoding, and scaling for the churn prediction project.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_cleaned_data(filepath='data/processed/cleaned_data.csv'):
    """Load the cleaned dataset"""
    df = pd.read_csv(filepath)
    print(f"✓ Cleaned data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def create_new_features(df):
    """Create additional features that might be useful for prediction"""
    df_fe = df.copy()

    # Tenure groups
    df_fe['TenureGroup'] = pd.cut(df_fe['tenure'], bins=[0, 12, 24, 48, 72], 
                                    labels=['0-1 year', '1-2 years', '2-4 years', '4-6 years'])

    # Average monthly charges per tenure month
    df_fe['AvgChargesPerTenure'] = df_fe['MonthlyCharges'] / (df_fe['tenure'] + 1)

    # Total to monthly charges ratio
    df_fe['TotalToMonthlyRatio'] = df_fe['TotalCharges'] / (df_fe['MonthlyCharges'] + 1)

    # Number of services (count of 'Yes' services)
    service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

    # Binary encoding for service count
    for col in service_cols:
        if col in df_fe.columns:
            df_fe[f'{col}_Binary'] = df_fe[col].apply(lambda x: 1 if x == 'Yes' else 0)

    df_fe['TotalServices'] = sum([df_fe[f'{col}_Binary'] for col in service_cols if f'{col}_Binary' in df_fe.columns])

    # Has premium services
    premium_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
    df_fe['HasPremiumServices'] = df_fe[premium_services].apply(
        lambda x: 1 if (x == 'Yes').any() else 0, axis=1
    )

    print(f"✓ New features created:")
    print(f"  - TenureGroup, AvgChargesPerTenure, TotalToMonthlyRatio")
    print(f"  - TotalServices, HasPremiumServices")

    return df_fe

def encode_features(df):
    """Encode categorical variables"""
    df_encoded = df.copy()

    # Binary encoding for binary categorical variables
    binary_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
                   'PaperlessBilling']

    for col in binary_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0})

    # One-hot encoding for multi-class categorical variables
    categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                       'Contract', 'PaymentMethod', 'TenureGroup']

    for col in categorical_cols:
        if col in df_encoded.columns:
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(col, axis=1, inplace=True)

    # Drop service binary columns used for feature creation
    service_binary_cols = [col for col in df_encoded.columns if col.endswith('_Binary')]
    df_encoded.drop(service_binary_cols, axis=1, inplace=True)

    print(f"\n✓ Features encoded: {df_encoded.shape[1]} total columns")

    return df_encoded

def scale_features(X_train, X_test):
    """Scale numerical features"""
    scaler = StandardScaler()

    # Identify numerical columns
    numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

    # Fit on training data and transform both
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    # Save scaler for future use
    joblib.dump(scaler, 'models/scaler.pkl')
    print(f"✓ Features scaled: {len(numerical_cols)} numerical features")

    return X_train, X_test, scaler

def prepare_train_test_split(df, test_size=0.2, random_state=42):
    """Split data into training and testing sets"""
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\n✓ Train-Test Split:")
    print(f"  - Training samples: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
    print(f"  - Testing samples: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")
    print(f"  - Churn rate in train: {y_train.mean()*100:.1f}%")
    print(f"  - Churn rate in test: {y_test.mean()*100:.1f}%")

    return X_train, X_test, y_train, y_test

def save_processed_features(X_train, X_test, y_train, y_test):
    """Save the processed features and target variables"""
    X_train.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    print(f"\n✓ Processed features saved to data/processed/")

def main():
    """Main execution function"""
    print("="*60)
    print("FEATURE ENGINEERING PIPELINE")
    print("="*60)

    # Load cleaned data
    df = load_cleaned_data()

    # Create new features
    df_fe = create_new_features(df)

    # Encode features
    df_encoded = encode_features(df_fe)

    # Prepare train-test split
    X_train, X_test, y_train, y_test = prepare_train_test_split(df_encoded)

    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Save processed features
    save_processed_features(X_train_scaled, X_test_scaled, y_train, y_test)

    print("\n" + "="*60)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nFinal feature count: {X_train_scaled.shape[1]}")

if __name__ == "__main__":
    main()

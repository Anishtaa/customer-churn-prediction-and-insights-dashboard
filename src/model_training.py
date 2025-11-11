"""
Model Training Module
This module trains multiple ML models and performs hyperparameter tuning.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_train_data():
    """Load training data"""
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    print(f"✓ Training data loaded: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    return X_train, y_train

def handle_class_imbalance(X_train, y_train):
    """Apply SMOTE to handle class imbalance"""
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    print(f"\n✓ Class Imbalance Handled (SMOTE):")
    print(f"  - Original: {len(y_train)} samples, Churn rate: {y_train.mean()*100:.1f}%")
    print(f"  - Balanced: {len(y_train_balanced)} samples, Churn rate: {y_train_balanced.mean()*100:.1f}%")

    return X_train_balanced, y_train_balanced

def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression model (Baseline)"""
    print("\n" + "="*60)
    print("Training Logistic Regression (Baseline)")
    print("="*60)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, 'models/logistic_regression.pkl')
    print("✓ Logistic Regression trained and saved")

    return model

def train_random_forest(X_train, y_train):
    """Train Random Forest model"""
    print("\n" + "="*60)
    print("Training Random Forest")
    print("="*60)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, 'models/random_forest.pkl')
    print("✓ Random Forest trained and saved")

    return model

def train_xgboost(X_train, y_train):
    """Train XGBoost model"""
    print("\n" + "="*60)
    print("Training XGBoost")
    print("="*60)

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, 'models/xgboost_model.pkl')
    print("✓ XGBoost trained and saved")

    return model

def train_neural_network(X_train, y_train):
    """Train Neural Network (ANN) model"""
    print("\n" + "="*60)
    print("Training Neural Network (ANN)")
    print("="*60)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, 'models/neural_network.pkl')
    print("✓ Neural Network trained and saved")

    return model

def tune_xgboost(X_train, y_train):
    """Perform hyperparameter tuning for XGBoost"""
    print("\n" + "="*60)
    print("Hyperparameter Tuning for XGBoost (GridSearchCV)")
    print("="*60)

    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }

    # Create base model
    xgb_base = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )

    # Perform grid search
    grid_search = GridSearchCV(
        xgb_base,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\nGrid Search in progress... (this may take several minutes)")
    grid_search.fit(X_train, y_train)

    print(f"\n✓ Best Parameters: {grid_search.best_params_}")
    print(f"✓ Best ROC-AUC Score: {grid_search.best_score_:.4f}")

    # Save best model
    best_model = grid_search.best_estimator_
    joblib.dump(best_model, 'models/xgboost_tuned.pkl')
    joblib.dump(best_model, 'models/best_model.pkl')  # Save as best model
    print("✓ Tuned XGBoost saved as best_model.pkl")

    return best_model, grid_search.best_params_

def main():
    """Main execution function"""
    print("="*60)
    print("MODEL TRAINING PIPELINE")
    print("="*60)

    # Load training data
    X_train, y_train = load_train_data()

    # Handle class imbalance
    X_train_balanced, y_train_balanced = handle_class_imbalance(X_train, y_train)

    # Train baseline models
    lr_model = train_logistic_regression(X_train_balanced, y_train_balanced)
    rf_model = train_random_forest(X_train_balanced, y_train_balanced)
    xgb_model = train_xgboost(X_train_balanced, y_train_balanced)
    ann_model = train_neural_network(X_train_balanced, y_train_balanced)

    # Hyperparameter tuning for best model (XGBoost)
    best_model, best_params = tune_xgboost(X_train_balanced, y_train_balanced)

    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nModels saved in 'models/' directory:")
    print("  - logistic_regression.pkl")
    print("  - random_forest.pkl")
    print("  - xgboost_model.pkl")
    print("  - neural_network.pkl")
    print("  - xgboost_tuned.pkl")
    print("  - best_model.pkl (Tuned XGBoost)")

if __name__ == "__main__":
    main()

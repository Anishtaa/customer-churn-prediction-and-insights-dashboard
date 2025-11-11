"""
Model Evaluation Module
This module evaluates trained models and generates performance reports.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, confusion_matrix, classification_report, roc_curve)
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_test_data():
    """Load test data"""
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()
    print(f"✓ Test data loaded: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    return X_test, y_test

def load_models():
    """Load all trained models"""
    models = {
        'Logistic Regression': joblib.load('models/logistic_regression.pkl'),
        'Random Forest': joblib.load('models/random_forest.pkl'),
        'XGBoost': joblib.load('models/xgboost_model.pkl'),
        'Neural Network': joblib.load('models/neural_network.pkl'),
        'XGBoost (Tuned)': joblib.load('models/xgboost_tuned.pkl')
    }
    print(f"\n✓ {len(models)} models loaded")
    return models

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a single model"""
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    }

    return metrics, y_pred, y_pred_proba

def plot_confusion_matrices(models, X_test, y_test):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for idx, (model_name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
        axes[idx].set_title(f'{model_name}\nConfusion Matrix')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    # Hide unused subplot
    axes[-1].axis('off')

    plt.tight_layout()
    plt.savefig('models/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("✓ Confusion matrices saved to models/confusion_matrices.png")
    plt.close()

def plot_roc_curves(models, X_test, y_test):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))

    for model_name, model in models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)

        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curves saved to models/roc_curves.png")
    plt.close()

def get_feature_importance(model, feature_names, model_name, top_n=15):
    """Extract and plot feature importance"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        print(f"Feature importance not available for {model_name}")
        return None

    # Create DataFrame
    feature_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    # Plot
    plt.figure(figsize=(10, 8))
    top_features = feature_imp.head(top_n)
    plt.barh(range(len(top_features)), top_features['Importance'], color='steelblue')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances - {model_name}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    filename = f"models/feature_importance_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance saved to {filename}")
    plt.close()

    return feature_imp

def generate_evaluation_report(results_df):
    """Generate and save evaluation report"""
    report = []
    report.append("="*80)
    report.append("CHURN PREDICTION MODEL EVALUATION REPORT")
    report.append("="*80)
    report.append("")
    report.append("Model Performance Comparison:")
    report.append("-"*80)
    report.append(results_df.to_string(index=False))
    report.append("")
    report.append("="*80)
    report.append("Key Findings:")
    report.append("="*80)

    # Find best model for each metric
    best_model = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
    best_auc = results_df['ROC-AUC'].max()

    report.append(f"\n✓ Best Overall Model: {best_model}")
    report.append(f"  - ROC-AUC Score: {best_auc:.4f}")
    report.append(f"  - Accuracy: {results_df.loc[results_df['Model']==best_model, 'Accuracy'].values[0]:.4f}")
    report.append(f"  - Precision: {results_df.loc[results_df['Model']==best_model, 'Precision'].values[0]:.4f}")
    report.append(f"  - Recall: {results_df.loc[results_df['Model']==best_model, 'Recall'].values[0]:.4f}")
    report.append(f"  - F1-Score: {results_df.loc[results_df['Model']==best_model, 'F1-Score'].values[0]:.4f}")

    report.append("\n" + "="*80)
    report.append("EVALUATION COMPLETED")
    report.append("="*80)

    report_text = "\n".join(report)

    # Save to file
    with open("evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + report_text)
    print("\n✓ Evaluation report saved to models/evaluation_report.txt")

def main():
    """Main execution function"""
    print("="*60)
    print("MODEL EVALUATION PIPELINE")
    print("="*60)

    # Load test data
    X_test, y_test = load_test_data()

    # Load all models
    models = load_models()

    # Evaluate all models
    print("\n" + "="*60)
    print("Evaluating Models...")
    print("="*60)

    results = []
    for model_name, model in models.items():
        metrics, _, _ = evaluate_model(model, X_test, y_test, model_name)
        results.append(metrics)
        print(f"✓ {model_name} evaluated")

    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.round(4)

    # Save results
    results_df.to_csv('models/model_comparison.csv', index=False)
    print("\n✓ Results saved to models/model_comparison.csv")

    # Generate visualizations
    print("\n" + "="*60)
    print("Generating Visualizations...")
    print("="*60)

    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)

    # Feature importance for best model (XGBoost Tuned)
    best_model = models['XGBoost (Tuned)']
    feature_names = X_test.columns.tolist()
    feature_imp = get_feature_importance(best_model, feature_names, 'XGBoost (Tuned)')

    if feature_imp is not None:
        feature_imp.to_csv('models/feature_importance.csv', index=False)
        print("✓ Feature importance saved to models/feature_importance.csv")

    # Generate report
    print("\n" + "="*60)
    print("Generating Final Report...")
    print("="*60)
    generate_evaluation_report(results_df)

if __name__ == "__main__":
    main()

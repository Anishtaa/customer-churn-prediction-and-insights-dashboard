"""
Helper Utilities Module
Contains utility functions used across the project.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def print_section_header(title, width=60):
    """Print a formatted section header"""
    print("\n" + "="*width)
    print(title.center(width))
    print("="*width + "\n")

def print_metrics(y_true, y_pred, y_pred_proba=None, model_name="Model"):
    """Print classification metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"{model_name} Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")

    if y_pred_proba is not None:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        print(f"  ROC-AUC:   {roc_auc:.4f}")

    print()

def get_churn_insights(df):
    """Generate churn insights from dataset"""
    insights = {
        'total_customers': len(df),
        'churned_customers': df['Churn'].sum(),
        'churn_rate': df['Churn'].mean() * 100,
        'avg_tenure': df['tenure'].mean(),
        'avg_monthly_charges': df['MonthlyCharges'].mean(),
        'contract_churn': df.groupby('Contract')['Churn'].mean() * 100,
        'payment_churn': df.groupby('PaymentMethod')['Churn'].mean() * 100,
        'internet_churn': df.groupby('InternetService')['Churn'].mean() * 100
    }
    return insights

def create_tenure_groups(df):
    """Create tenure group categories"""
    df['TenureGroup'] = pd.cut(
        df['tenure'], 
        bins=[0, 12, 24, 48, 72], 
        labels=['0-1 year', '1-2 years', '2-4 years', '4-6 years']
    )
    return df

def calculate_customer_value(monthly_charges, tenure, discount_rate=0.1):
    """Calculate customer lifetime value"""
    # Simple CLV calculation
    clv = monthly_charges * tenure * (1 - discount_rate)
    return clv

def generate_retention_recommendations(churn_probability, customer_features):
    """Generate personalized retention recommendations"""
    recommendations = []

    if churn_probability > 0.7:
        recommendations.append("🔴 HIGH RISK: Immediate intervention required")
        recommendations.append("📞 Schedule urgent retention call")
        recommendations.append("🎁 Offer: 25% discount on annual contract")
    elif churn_probability > 0.4:
        recommendations.append("🟡 MEDIUM RISK: Proactive engagement needed")
        recommendations.append("💬 Send personalized retention email")
        recommendations.append("🎉 Offer: Free premium service trial")
    else:
        recommendations.append("🟢 LOW RISK: Continue regular engagement")
        recommendations.append("📧 Include in loyalty program")
        recommendations.append("⭐ Send satisfaction survey")

    # Feature-specific recommendations
    if customer_features.get('Contract') == 'Month-to-month':
        recommendations.append("📝 Incentivize annual contract upgrade")

    if customer_features.get('tenure', 12) < 12:
        recommendations.append("👋 Enroll in new customer success program")

    if customer_features.get('PaymentMethod') == 'Electronic check':
        recommendations.append("💳 Promote automatic payment methods")

    return recommendations

def format_currency(value):
    """Format value as currency"""
    return f"${value:,.2f}"

def format_percentage(value):
    """Format value as percentage"""
    return f"{value:.1f}%"

# Sample customer data template for batch predictions
SAMPLE_CUSTOMER_TEMPLATE = {
    'gender': 'Female',
    'SeniorCitizen': 'No',
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 12,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'DSL',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 70.0,
    'TotalCharges': 840.0
}

def create_sample_dataset(n_samples=100):
    """Create a sample dataset for testing"""
    samples = []
    for _ in range(n_samples):
        sample = SAMPLE_CUSTOMER_TEMPLATE.copy()
        # Add some randomization
        sample['tenure'] = np.random.randint(1, 72)
        sample['MonthlyCharges'] = np.random.uniform(20, 120)
        sample['TotalCharges'] = sample['MonthlyCharges'] * sample['tenure']
        samples.append(sample)

    return pd.DataFrame(samples)

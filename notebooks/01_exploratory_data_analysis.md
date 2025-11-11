# Customer Churn Prediction - Data Exploration

## 1. Import Libraries
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
```

## 2. Load Data
```python
# Load the dataset
df = pd.read_csv('../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Display basic information
print(f"Dataset Shape: {df.shape}")
print(f"\nColumn Names:\n{df.columns.tolist()}")
print(f"\nFirst Few Rows:")
df.head()
```

## 3. Data Overview
```python
# Data types
print("Data Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Summary statistics
print("\nSummary Statistics:")
df.describe()
```

## 4. Target Variable Analysis
```python
# Churn distribution
churn_counts = df['Churn'].value_counts()
churn_percentage = df['Churn'].value_counts(normalize=True) * 100

print(f"Churn Distribution:")
print(churn_counts)
print(f"\nChurn Percentage:")
print(churn_percentage)

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Count plot
sns.countplot(data=df, x='Churn', ax=ax1, palette=['green', 'red'])
ax1.set_title('Churn Distribution', fontsize=14, fontweight='bold')
ax1.set_xlabel('Churn Status')
ax1.set_ylabel('Count')

# Pie chart
ax2.pie(churn_counts, labels=['No', 'Yes'], autopct='%1.1f%%', 
        colors=['green', 'red'], startangle=90)
ax2.set_title('Churn Percentage', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()
```

## 5. Numerical Features Analysis
```python
# Numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_cols.remove('SeniorCitizen')  # This is actually categorical

print(f"Numerical Features: {numerical_cols}")

# Distribution of numerical features
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, col in enumerate(numerical_cols):
    if col != 'SeniorCitizen':
        sns.histplot(data=df, x=col, hue='Churn', kde=True, ax=axes[idx])
        axes[idx].set_title(f'{col} Distribution by Churn')

plt.tight_layout()
plt.show()
```

## 6. Categorical Features Analysis
```python
# Select key categorical features
categorical_features = ['Contract', 'PaymentMethod', 'InternetService', 
                       'OnlineSecurity', 'TechSupport']

# Create visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for idx, feature in enumerate(categorical_features):
    # Calculate churn rate by category
    churn_rate = df.groupby(feature)['Churn'].apply(
        lambda x: (x == 'Yes').sum() / len(x) * 100
    ).sort_values(ascending=False)

    # Plot
    churn_rate.plot(kind='bar', ax=axes[idx], color='steelblue')
    axes[idx].set_title(f'Churn Rate by {feature}')
    axes[idx].set_ylabel('Churn Rate (%)')
    axes[idx].set_xlabel(feature)
    axes[idx].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
```

## 7. Correlation Analysis
```python
# Encode categorical variables for correlation
df_encoded = df.copy()
df_encoded['Churn'] = df_encoded['Churn'].map({'Yes': 1, 'No': 0})

# Select numerical columns
numerical_data = df_encoded[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]

# Convert TotalCharges to numeric
numerical_data['TotalCharges'] = pd.to_numeric(numerical_data['TotalCharges'], errors='coerce')
numerical_data.fillna(0, inplace=True)

# Correlation matrix
correlation = numerical_data.corr()

# Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

## 8. Key Insights
```python
insights = []

# Contract type insight
contract_churn = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
insights.append(f"✓ Month-to-month contracts have {contract_churn['Month-to-month']:.1f}% churn rate")

# Tenure insight
short_tenure_churn = df[df['tenure'] <= 12]['Churn'].apply(lambda x: 1 if x == 'Yes' else 0).mean() * 100
long_tenure_churn = df[df['tenure'] > 12]['Churn'].apply(lambda x: 1 if x == 'Yes' else 0).mean() * 100
insights.append(f"✓ Customers with tenure ≤12 months: {short_tenure_churn:.1f}% churn rate")
insights.append(f"✓ Customers with tenure >12 months: {long_tenure_churn:.1f}% churn rate")

# Payment method insight
payment_churn = df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
highest_churn_payment = payment_churn.idxmax()
insights.append(f"✓ {highest_churn_payment}: {payment_churn[highest_churn_payment]:.1f}% churn rate")

print("KEY INSIGHTS:")
print("="*50)
for insight in insights:
    print(insight)
```

## 9. Next Steps
- Feature engineering
- Handle missing values
- Encode categorical variables
- Scale numerical features
- Build predictive models

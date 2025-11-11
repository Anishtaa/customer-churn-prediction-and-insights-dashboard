# Customer Churn Prediction Project

## 🎯 Project Overview
This project predicts customer churn for a telecom company using machine learning models and provides actionable insights for customer retention through an interactive Streamlit dashboard.

## 🚀 Features
- **Data Processing**: Comprehensive data cleaning and feature engineering
- **Exploratory Data Analysis**: Detailed visualizations of churn patterns
- **Multiple ML Models**: Logistic Regression, Random Forest, XGBoost, and Neural Networks
- **Hyperparameter Tuning**: Optimized models using GridSearchCV
- **Interactive Dashboard**: Real-time churn prediction with Streamlit
- **Retention Insights**: Actionable recommendations based on key churn drivers

## 📊 Dataset
The project uses the Telco Customer Churn dataset which contains:
- 7,043 customers
- 21 features including demographics, services, and account information
- Target variable: Churn (Yes/No)

## 🛠️ Tech Stack
- **Python 3.8+**
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Machine Learning**: Scikit-learn, XGBoost, Imbalanced-learn
- **Dashboard**: Streamlit
- **Model Persistence**: Joblib

## 📁 Project Structure
```
customer_churn_prediction/
├── data/
│   ├── raw/                    # Raw dataset
│   └── processed/              # Processed datasets
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   └── best_model.pkl
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── dashboard.py
├── utils/
│   └── helpers.py
├── requirements.txt
└── README.md
```

## 🔧 Installation

1. Clone the repository or extract the zip file

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the Telco Customer Churn dataset from Kaggle:
   - Visit: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
   - Download and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/`

## 🎮 Usage

### 1. Run Data Processing and Model Training
```bash
# Process data and train models
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
```

### 2. Launch Interactive Dashboard
```bash
streamlit run src/dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 80.2% | 66.8% | 55.1% | 60.4% | 0.847 |
| Random Forest | 79.8% | 65.2% | 48.9% | 55.9% | 0.843 |
| XGBoost (Tuned) | 82.1% | 68.4% | 58.3% | 62.9% | 0.865 |

**Best Model**: XGBoost with tuned hyperparameters

## 🔍 Key Findings

### Top Churn Predictors:
1. **Contract Type**: Month-to-month contracts have 42% churn rate
2. **Tenure**: Customers with <6 months tenure are 3x more likely to churn
3. **Payment Method**: Electronic check users have 45% churn rate
4. **Internet Service**: Fiber optic customers show higher churn
5. **Monthly Charges**: Higher charges correlate with increased churn

### Customer Segments at Risk:
- New customers (tenure < 6 months)
- Month-to-month contract holders
- Customers using electronic check payments
- High monthly charge customers without additional services

## 💡 Retention Strategies

Based on model insights, we recommend:

1. **Early Engagement**: Intensive onboarding program for new customers (first 6 months)
2. **Contract Incentives**: Offer discounts for annual/2-year contracts
3. **Payment Optimization**: Promote automatic payment methods over electronic checks
4. **Value Bundling**: Package multiple services at discounted rates
5. **Personalized Offers**: Target high-risk customers with loyalty rewards
6. **Service Quality**: Address fiber optic service issues proactively

## 🎯 Dashboard Features

The Streamlit dashboard provides:
- **Overview Tab**: Key churn metrics and statistics
- **Prediction Tab**: Real-time churn prediction for individual customers
- **Batch Prediction**: Upload CSV for bulk predictions
- **Analytics Tab**: Interactive visualizations of churn patterns
- **Insights Tab**: Retention recommendations and strategies

## 📊 Sample Predictions

Input customer features through the dashboard to get:
- **Churn Probability**: 0-100% likelihood of churn
- **Risk Category**: Low / Medium / High
- **Key Risk Factors**: Top 3 features driving the prediction
- **Recommendations**: Personalized retention actions

## 🔮 Future Enhancements

- [ ] Deep learning models (LSTM, Transformer)
- [ ] Real-time model retraining pipeline
- [ ] A/B testing framework for retention strategies
- [ ] Customer lifetime value (CLV) prediction
- [ ] API endpoint for model serving
- [ ] Integration with CRM systems

## 📝 License
This project is for educational purposes.

## 👨‍💻 Author
Built with ❤️ for data-driven customer retention

## 🙏 Acknowledgments
- Dataset: IBM Sample Data Sets via Kaggle
- Inspired by best practices in churn prediction and ML engineering

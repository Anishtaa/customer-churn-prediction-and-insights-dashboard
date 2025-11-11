# Setup and Installation Guide

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- 8GB RAM minimum (16GB recommended for model training)

## Step-by-Step Installation

### 1. Extract the Project
```bash
unzip customer_churn_prediction.zip
cd customer_churn_prediction
```

### 2. Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
1. Visit: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Create directory structure:
```bash
mkdir -p data/raw
```
4. Place the downloaded CSV file in `data/raw/`

## Running the Project

### Option 1: Complete Pipeline (Recommended for First Time)

Run all steps in sequence:

```bash
# Step 1: Data Preprocessing
python src/data_preprocessing.py

# Step 2: Feature Engineering
python src/feature_engineering.py

# Step 3: Model Training (this may take 10-20 minutes)
python src/model_training.py

# Step 4: Model Evaluation
python src/model_evaluation.py

# Step 5: Launch Dashboard
streamlit run src/dashboard.py
```

### Option 2: Quick Start (if models are already trained)

```bash
streamlit run src/dashboard.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`

## Project Workflow

```
1. Data Preparation
   ├── Load raw data
   ├── Clean missing values
   ├── Handle data types
   └── Save cleaned data

2. Feature Engineering
   ├── Create new features
   ├── Encode categorical variables
   ├── Scale numerical features
   └── Train-test split

3. Model Training
   ├── Handle class imbalance (SMOTE)
   ├── Train baseline models
   │   ├── Logistic Regression
   │   ├── Random Forest
   │   ├── XGBoost
   │   └── Neural Network
   └── Hyperparameter tuning

4. Model Evaluation
   ├── Calculate metrics
   ├── Generate visualizations
   ├── Feature importance analysis
   └── Model comparison report

5. Dashboard Deployment
   ├── Overview statistics
   ├── Churn analysis
   ├── Individual predictions
   ├── Batch predictions
   └── Retention insights
```

## Dashboard Features

### Overview Tab
- Total customers and churn statistics
- Churn distribution visualization
- Monthly charges distribution by churn status

### Churn Analysis Tab
- Churn by contract type
- Churn by tenure groups
- Churn by payment method
- Churn by internet service type

### Predict Churn Tab
- Interactive form for customer details
- Real-time churn prediction
- Risk level assessment
- Personalized retention recommendations

### Batch Prediction Tab
- Upload CSV file with multiple customers
- Bulk churn predictions
- Risk categorization
- Download results

### Retention Insights Tab
- Top churn predictors
- Recommended retention strategies
- ROI calculator for retention programs

## Troubleshooting

### Issue: "Data file not found"
**Solution:** Ensure you've downloaded the dataset and placed it in `data/raw/`

### Issue: "Model not found"
**Solution:** Run the model training script first:
```bash
python src/model_training.py
```

### Issue: "Module not found"
**Solution:** Install all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: Dashboard not loading
**Solution:** Check if Streamlit is installed and port 8501 is available:
```bash
pip show streamlit
streamlit --version
```

### Issue: Out of memory during training
**Solution:** 
- Reduce parameter grid in hyperparameter tuning
- Use a smaller subset of data for testing
- Close other applications

## Performance Tips

1. **Faster Training:** Reduce GridSearchCV parameters in `model_training.py`
2. **Better Accuracy:** Increase n_estimators and adjust hyperparameters
3. **Dashboard Speed:** Cache is automatically enabled in Streamlit

## Expected Training Time

- Data Preprocessing: ~30 seconds
- Feature Engineering: ~1 minute
- Model Training: 
  - Base models: 2-5 minutes
  - Hyperparameter tuning: 10-20 minutes
- Model Evaluation: ~2 minutes

Total: ~15-30 minutes for complete pipeline

## Directory Structure After Running

```
customer_churn_prediction/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       ├── cleaned_data.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   ├── neural_network.pkl
│   ├── xgboost_tuned.pkl
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance_xgboost_(tuned).png
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── evaluation_report.txt
├── notebooks/ (empty - for your own analysis)
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── dashboard.py
├── utils/
│   └── helpers.py
├── requirements.txt
├── README.md
└── SETUP_GUIDE.md (this file)
```

## Next Steps

After running the complete pipeline:

1. **Explore the Dashboard:** Test different customer scenarios
2. **Analyze Results:** Review model comparison and feature importance
3. **Customize Models:** Modify hyperparameters in model_training.py
4. **Add Features:** Create new features in feature_engineering.py
5. **Deploy:** Consider deploying to Streamlit Cloud or Heroku

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify dataset is in correct location

## License
This project is for educational purposes.

---
Built with ❤️ using Python, Scikit-learn, XGBoost, and Streamlit

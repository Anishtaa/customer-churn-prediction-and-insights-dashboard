#!/usr/bin/env python3
"""
Quick Start Script
This script runs the complete pipeline in one go.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print("\n" + "="*60)
    print(f"🚀 {description}")
    print("="*60)

    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(result.stdout)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}")
        print(e.stderr)
        return False

def main():
    """Main execution"""
    print("""
    ========================================================
         CUSTOMER CHURN PREDICTION - QUICK START
         Complete Pipeline Execution
    ========================================================
    """)

    # Check if data exists
    if not os.path.exists('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'):
        print("❌ Dataset not found!")
        print("\nPlease download the dataset from:")
        print("https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print("\nAnd place it in: data/raw/")
        sys.exit(1)

    steps = [
        ("python src/data_preprocessing.py", "Data Preprocessing"),
        ("python src/feature_engineering.py", "Feature Engineering"),
        ("python src/model_training.py", "Model Training"),
        ("python src/model_evaluation.py", "Model Evaluation"),
    ]

    for command, description in steps:
        if not run_command(command, description):
            print(f"\n❌ Pipeline failed at: {description}")
            sys.exit(1)

    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\n🎉 All models trained and evaluated!")
    print("\n🚀 Launch the dashboard with:")
    print("   streamlit run src/dashboard.py")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()

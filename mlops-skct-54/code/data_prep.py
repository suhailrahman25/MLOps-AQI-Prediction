import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os

def perform_eda(df, output_dir="output/eda"):
    """
    Perform Exploratory Data Analysis and generate 3 required plots.
    - AQI distribution
    - Feature vs AQI (PM2.5 vs AQI)
    - Correlation heatmap
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: AQI Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(df['AQI'], bins=30, kde=True, color='blue')
    plt.title('AQI Distribution')
    plt.xlabel('AQI')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(output_dir, 'aqi_distribution.png'))
    plt.close()
    
    # Plot 2: Feature vs AQI (PM2.5 vs AQI)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='PM2.5', y='AQI', data=df, color='green', alpha=0.6)
    plt.title('PM2.5 vs AQI')
    plt.xlabel('PM2.5')
    plt.ylabel('AQI')
    plt.savefig(os.path.join(output_dir, 'feature_vs_aqi.png'))
    plt.close()
    
    # Plot 3: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()
    
    print(f"EDA plots saved to {output_dir}")

def load_and_prepare_data(filepath="data/aqi_dataset.csv", test_size=0.2, random_state=42):
    """
    Load data, clean (if needed), execute EDA, and split into train/test sets.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please generate or provide the dataset.")
        
    df = pd.read_csv(filepath)
    
    # Basic Cleaning: drop missing values if any
    df = df.dropna()
    
    # Perform EDA
    perform_eda(df, output_dir=os.path.join(os.path.dirname(os.path.dirname(filepath)), 'output', 'eda'))
    
    # Split features and target
    X = df.drop('AQI', axis=1)
    y = df['AQI']
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    print(f"Data prepared: Train size={X_train.shape[0]}, Test size={X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test the preparation script
    load_and_prepare_data(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "aqi_dataset.csv"))

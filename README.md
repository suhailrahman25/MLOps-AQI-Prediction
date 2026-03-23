FLOOD RISK PREDICTION - MLOps PROJECT

PROJECT OVERVIEW
This project focuses on predicting the risk of flooding using machine learning techniques and MLOps practices. The model analyzes environmental and weather-related features to determine whether a flood is likely to occur.

DATASET
The dataset used contains environmental parameters such as rainfall, temperature, humidity, river level, soil moisture, and elevation.

Target Variable
FloodRisk
1 indicates flood
0 indicates no flood

EXPLORATORY DATA ANALYSIS
The dataset was analyzed using visualization techniques. The following plots were created:
Flood vs Non-Flood count plot
Rainfall vs Flood Risk analysis
Correlation heatmap

Key Insight
Rainfall and river level are the most important factors influencing flood occurrence.

MODEL BUILDING
Two machine learning models were used:
Logistic Regression
Random Forest Classifier

Multiple experiments were conducted using different hyperparameters and random seeds.

MLFLOW EXPERIMENT TRACKING
Experiment Name: SKCT_54_FloodRisk

More than 12 experiments were conducted.
The following metrics were logged:
F1 Score
Precision
Recall
ROC-AUC
Training Time
Model Size
Random Seed

The best-performing model was selected and saved using MLflow.

BEST MODEL
The Random Forest Classifier performed best with the highest F1 score and ROC-AUC, making it suitable for predicting flood risk.

PROJECT STRUCTURE

mlops-skct-54
code
training.py
data_prep.py
train_pipeline.py
evaluate.py
pipeline_54.yml

notebooks
eda.ipynb

screenshots
mlflow.png

requirements.txt
README.md

HOW TO RUN THE PROJECT

Step 1 Install Dependencies
pip install -r requirements.txt

Step 2 Run Training
cd code
python training.py

Step 3 Start MLflow UI
mlflow ui

Open in browser
http://127.0.0.1:5000

CHALLENGES FACED
A NumPy compatibility error occurred due to version mismatch between libraries. This was resolved by installing a compatible NumPy version and reinstalling dependencies.

MLflow initially logged only one run, which was fixed by placing mlflow.start_run inside a loop for multiple experiments.

TECHNOLOGIES USED
Python
Scikit-learn
MLflow
Pandas
NumPy
Matplotlib
Seaborn

CONCLUSION
This project demonstrates the use of machine learning and MLOps practices to build a reliable flood prediction system. MLflow helps track experiments and improves reproducibility of results.

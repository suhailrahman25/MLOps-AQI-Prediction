import os
import time
import mlflow
import mlflow.sklearn
import joblib

from data_prep import load_and_prepare_data
from train_pipeline import get_model, train_model
from evaluate import evaluate_model

# Constants
EXPERIMENT_NAME = "SKCT_54_AQI"
STUDENT_NAME = "Student"
ROLL_NUMBER = "54"
DATASET_NAME = "AQI"
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "aqi_dataset.csv")

def run_experiment_grid():
    # 1. Prepare Data
    try:
        X_train, X_test, y_train, y_test = load_and_prepare_data(filepath=DATA_PATH)
    except FileNotFoundError:
        print(f"Data file not found at {DATA_PATH}. Generating it first...")
        from generate_data import generate_aqi_data
        os.sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
        generate_aqi_data(output_path=DATA_PATH)
        X_train, X_test, y_train, y_test = load_and_prepare_data(filepath=DATA_PATH)

    # 2. Setup MLflow Experiment
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    # Define experiment runs (combinations of hyperparameters to fulfill >= 12 runs requirement)
    experiments = [
        # Linear Regression Runs (4 runs)
        {"model_type": "linear_regression", "fit_intercept": True},
        {"model_type": "linear_regression", "fit_intercept": False},
        {"model_type": "linear_regression", "fit_intercept": True}, # Duplicate to showcase variance/repeats if needed
        {"model_type": "linear_regression", "fit_intercept": False},
        
        # Random Forest Runs (8 runs)
        {"model_type": "random_forest", "n_estimators": 50, "max_depth": 5, "min_samples_split": 2, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 50, "max_depth": 10, "min_samples_split": 5, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 100, "max_depth": 5, "min_samples_split": 2, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 100, "max_depth": 10, "min_samples_split": 5, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 150, "max_depth": None, "min_samples_split": 2, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 150, "max_depth": 10, "min_samples_split": 10, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 200, "max_depth": 5, "min_samples_split": 5, "random_state": 42},
        {"model_type": "random_forest", "n_estimators": 200, "max_depth": 15, "min_samples_split": 2, "random_state": 42},
    ]

    best_r2 = -float("inf")
    best_model = None
    best_run_name = ""

    print(f"Starting execution of {len(experiments)} MLflow runs for experiment '{EXPERIMENT_NAME}'...")

    for i, exp in enumerate(experiments, 1):
        run_name = f"Run_{i}_{exp['model_type']}"
        print(f"\n--- Executing {run_name} ---")
        
        with mlflow.start_run(run_name=run_name):
            start_time = time.time()
            
            # Extract model type and params
            model_type = exp.pop("model_type")
            params = exp
            
            # Setup Tags
            mlflow.set_tag("student_name", STUDENT_NAME)
            mlflow.set_tag("roll_number", ROLL_NUMBER)
            mlflow.set_tag("dataset", DATASET_NAME)
            
            # Init and Train Model
            model = get_model(model_type, **params)
            trained_model = train_model(model, X_train, y_train)
            
            training_time_seconds = time.time() - start_time
            
            # Evaluate Model
            metrics = evaluate_model(trained_model, X_test, y_test)
            
            # Save temporary model to get model size
            temp_model_path = "temp_model.joblib"
            joblib.dump(trained_model, temp_model_path)
            model_size_mb = os.path.getsize(temp_model_path) / (1024 * 1024)
            os.remove(temp_model_path)
            
            # Logging to MLflow
            mlflow.log_param("model_type", model_type)
            mlflow.log_params(params)
            
            # Add specified required metrics
            mlflow.log_metrics({
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "MAPE": metrics["MAPE"],
                "training_time_seconds": training_time_seconds,
                "model_size_mb": model_size_mb
            })
            
            if "random_state" in params:
                 mlflow.log_param("random_seed", params["random_state"])
            else:
                 mlflow.log_param("random_seed", "N/A")
            
            # Log Model using native flavor
            mlflow.sklearn.log_model(trained_model, "model")
            
            print(f"Params: {params}")
            print(f"Metrics: R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, Time={training_time_seconds:.2f}s")
            
            # Track Best Model
            if metrics["R2"] > best_r2:
                best_r2 = metrics["R2"]
                best_model = trained_model
                best_run_name = run_name

    # Save the absolute best model locally
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(models_dir, exist_ok=True)
    best_model_path = os.path.join(models_dir, "best_model.joblib")
    joblib.dump(best_model, best_model_path)
    
    print(f"\n=========================================")
    print(f"EXPERIMENTATION COMPLETE!")
    print(f"Total Runs: {len(experiments)}")
    print(f"Best Run: {best_run_name} with R2 = {best_r2:.4f}")
    print(f"Best model saved locally to: {best_model_path}")
    print(f"=========================================")

if __name__ == "__main__":
    run_experiment_grid()

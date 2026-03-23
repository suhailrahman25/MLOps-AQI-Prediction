import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE).
    Avoid division by zero by replacing zero values with a very small number, or omitting them.
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Ignore zero values to prevent inf, though AQI shouldn't be exactly 0 usually.
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and returns a dictionary of metrics.
    Metrics: MAE, RMSE, R2, MAPE
    """
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = calculate_mape(y_test, y_pred)
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape
    }

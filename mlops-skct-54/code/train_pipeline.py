from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def get_model(model_type, **kwargs):
    """
    Initialize and return the requested ML model with specific hyperparameters.
    
    Args:
        model_type (str): 'linear_regression' or 'random_forest'
        **kwargs: Hyperparameters for the model
        
    Returns:
        model instance
    """
    if model_type == 'linear_regression':
        # Linear Regression typically has few hyperparameters, but we can pass fit_intercept
        fit_intercept = kwargs.get('fit_intercept', True)
        return LinearRegression(fit_intercept=fit_intercept)
        
    elif model_type == 'random_forest':
        n_estimators = kwargs.get('n_estimators', 100)
        max_depth = kwargs.get('max_depth', None)
        min_samples_split = kwargs.get('min_samples_split', 2)
        random_state = kwargs.get('random_state', 42)
        
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

def train_model(model, X_train, y_train):
    """
    Train the model on the provided data.
    """
    model.fit(X_train, y_train)
    return model

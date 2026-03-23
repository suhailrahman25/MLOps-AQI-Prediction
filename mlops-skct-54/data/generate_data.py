import pandas as pd
import numpy as np
import os

def generate_aqi_data(num_samples=1000, output_path="aqi_dataset.csv"):
    np.random.seed(42)
    
    # Generate some synthetic pollutants data
    # AQI is typically a complex formula, but for this regression task, we'll
    # create a linear relationship with some noise.
    
    pm25 = np.random.uniform(10, 200, num_samples)
    pm10 = np.random.uniform(20, 300, num_samples)
    no2 = np.random.uniform(5, 100, num_samples)
    so2 = np.random.uniform(2, 50, num_samples)
    co = np.random.uniform(0.1, 10, num_samples)
    
    # Simple artificial formula to calculate AQI target variable
    aqi = (pm25 * 0.5) + (pm10 * 0.3) + (no2 * 0.8) + (so2 * 1.2) + (co * 5.0) + np.random.normal(0, 10, num_samples)
    aqi = np.clip(aqi, 0, 500) # Ensure it stays within realistic bounds (0-500)
    
    df = pd.DataFrame({
        'PM2.5': pm25,
        'PM10': pm10,
        'NO2': no2,
        'SO2': so2,
        'CO': co,
        'AQI': aqi
    })
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic AQI dataset with {num_samples} records at {output_path}")

if __name__ == "__main__":
    generate_aqi_data(output_path=os.path.join(os.path.dirname(__file__), "aqi_dataset.csv"))

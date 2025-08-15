import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
from datetime import datetime

def load_and_prepare_data():
    print("Loading real estate data...")
    df = pd.read_csv("cleaned_real_estate_data.csv")
    
    # Basic data cleaning
    df = df.dropna(subset=['price', 'bed', 'bath', 'house_size', 'acre_lot'])
    
    # Convert zip codes to string and pad with zeros
    df['zip_code'] = df['zip_code'].astype(str).str.zfill(5)
    
    # Handle dates and calculate age
    df['prev_sold_date'] = pd.to_datetime(df['prev_sold_date'], errors='coerce')
    current_date = pd.Timestamp.today()
    df['days_from_sold'] = (current_date - df['prev_sold_date']).dt.days
    df['days_from_sold'] = df['days_from_sold'].fillna(365)  # Default to 1 year if no date
    
    # Create log price target
    df['log_price'] = np.log1p(df['price'])
    
    # Create derived features
    df['total_rooms'] = df['bed'] + df['bath']
    df['bed_to_bath_ratio'] = df['bed'] / df['bath'].replace(0, 1)
    df['house_to_lot_ratio'] = df['house_size'] / (df['acre_lot'] + 0.1)
    df['size_efficiency'] = df['house_size'] / (df['bed'] + df['bath']).replace(0, 1)
    
    # Calculate frequency features
    zip_freq = df['zip_code'].value_counts().to_dict()
    df['zip_freq'] = df['zip_code'].map(zip_freq)
    
    city_freq = df['city'].value_counts().to_dict()
    df['city_freq'] = df['city'].map(city_freq)
    
    # Calculate median prices
    city_median_price = df.groupby('city')['price'].median().to_dict()
    df['city_median_price'] = df['city'].map(city_median_price)
    
    city_median_sqft = df.groupby('city')['house_size'].median().to_dict()
    df['city_median_sqft'] = df['city'].map(city_median_sqft)
    df['city_median_sqft'] = df['city_median_sqft'].fillna(2000)
    
    state_median_price = df.groupby('state')['price'].median().to_dict()
    df['state_median_price'] = df['state'].map(state_median_price)
    
    df['city_price_per_sqft'] = df['city_median_price'] / df['city_median_sqft']
    
    # For coordinates, we'll use approximations based on zip codes
    # This is simplified - in reality you'd use actual coordinate data
    df['lat'] = 40.0  # Default latitude
    df['lng'] = -100.0  # Default longitude
    df['distance_to_center'] = 5.0  # Default distance
    
    return df

def train_model():
    df = load_and_prepare_data()
    
    print(f"Dataset shape: {df.shape}")
    
    # Define features (same as in your UI)
    features = ['bed', 'bath', 'acre_lot', 'total_rooms', 'bed_to_bath_ratio', 
                'house_size', 'size_efficiency', 'house_to_lot_ratio', 'state_median_price',
                'city_median_price', 'city_price_per_sqft', 'days_from_sold', 'zip_freq', 
                'city_freq', 'distance_to_center', 'lat', 'lng']
    
    # Remove rows with missing values in key features
    df_clean = df.dropna(subset=features + ['log_price'])
    print(f"Clean dataset shape: {df_clean.shape}")
    
    X = df_clean[features]
    y = df_clean['log_price']
    
    print("Training Random Forest model...")
    rfr = RandomForestRegressor(
        n_estimators=200, 
        max_depth=25, 
        max_features='sqrt', 
        min_samples_split=5, 
        min_samples_leaf=2,
        n_jobs=-1, 
        random_state=42,
        verbose=1
    )
    
    rfr.fit(X, y)
    
    print("Saving model...")
    joblib.dump(rfr, "rfr_model.pkl")
    print("Model saved as 'rfr_model.pkl'")
    
    # Test prediction
    sample_input = X.iloc[0:1]
    prediction = rfr.predict(sample_input)
    predicted_price = np.expm1(prediction[0])
    actual_price = np.expm1(y.iloc[0])
    print(f"Test prediction: ${predicted_price:,.0f}")
    print(f"Actual price: ${actual_price:,.0f}")
    
    return rfr

if __name__ == "__main__":
    train_model()
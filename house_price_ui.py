import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import requests
import json
import os

print(f"Current Working Directory: {os.getcwd()}")

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page:", ["🏠 Price Prediction", "📈 Investment Score"])

if page == "🏠 Price Prediction":
    st.title("🏠 House Price Predictor")
    st.markdown("Get an estimated price for your property using machine learning")
elif page == "📈 Investment Score":
    st.title("📈 Investment Score Predictor")
    st.markdown("Evaluate the investment potential of your property")

@st.cache_resource
def load_price_model():
    model_path = r"C:\Users\lysan\Documents\HUVTSP\rfr_model.pkl"
    
    if os.path.exists(model_path):
        print(f"Price model found at: {model_path}")
        model = joblib.load(model_path)
        return model
    else:
        print(f"Price model file NOT found at: {model_path}")
        st.error("Model file 'rfr_model.pkl' not found. Please ensure the model file is in the same directory.")
        return None

@st.cache_resource
def load_investment_model():
    model_path = r"C:\Users\lysan\Documents\HUVTSP\investment_score_model.pkl"
    
    if os.path.exists(model_path):
        print(f"Investment model found at: {model_path}")
        model_data = joblib.load(model_path)
        return model_data
    else:
        print(f"Investment model file NOT found at: {model_path}")
        st.error("Investment model file 'investment_score_model.pkl' not found. Please ensure the model file is in the same directory.")
        return None

def get_state_data():
    state_median_prices = {
        'CA': 800000, 'NY': 650000, 'TX': 350000, 'FL': 400000, 'WA': 700000,
        'MA': 600000, 'NJ': 500000, 'VA': 450000, 'MD': 480000, 'CO': 520000,
        'OR': 550000, 'NV': 420000, 'AZ': 380000, 'NC': 320000, 'GA': 310000,
        'IL': 280000, 'OH': 200000, 'PA': 250000, 'MI': 180000, 'TN': 270000
    }
    return state_median_prices

def get_coordinates(zip_code):
    coords = {
        '90210': (34.0901, -118.4065),
        '10001': (40.7505, -73.9934),
        '60601': (41.8781, -87.6298),
        '33101': (25.7617, -80.1918),
        '94102': (37.7749, -122.4194)
    }
    return coords.get(zip_code, (39.8283, -98.5795))

def calculate_derived_features(data):
    data['total_rooms'] = data['bed'] + data['bath']
    data['bed_to_bath_ratio'] = data['bed'] / max(data['bath'], 1)
    data['house_to_lot_ratio'] = data['house_size'] / max(data['acre_lot'], 0.1)
    data['size_efficiency'] = data['house_size'] / max(data['total_rooms'], 1)
    
    state_prices = get_state_data()
    data['state_median_price'] = state_prices.get(data['state'], 350000)
    data['city_median_price'] = data['state_median_price'] * np.random.uniform(0.8, 1.2)
    data['city_median_sqft'] = 2000
    data['city_price_per_sqft'] = data['city_median_price'] / data['city_median_sqft']
    
    current_year = datetime.now().year
    data['days_from_sold'] = (current_year - data['age']) * 365
    
    data['zip_freq'] = 100
    data['city_freq'] = 50
    
    lat, lng = get_coordinates(data['zip_code'])
    data['lat'] = lat
    data['lng'] = lng
    data['distance_to_center'] = 5.0
    
    return data

def predict_price(model, input_data):
    features = ['bed', 'bath', 'acre_lot', 'total_rooms', 'bed_to_bath_ratio', 
                'house_size', 'size_efficiency', 'house_to_lot_ratio', 'state_median_price',
                'city_median_price', 'city_price_per_sqft', 'days_from_sold', 'zip_freq', 
                'city_freq', 'distance_to_center', 'lat', 'lng']
    
    feature_vector = [[input_data[feature] for feature in features]]
    log_price = model.predict(feature_vector)[0]
    price = np.expm1(log_price)
    return price

# Price Prediction Page
if page == "🏠 Price Prediction":
    model = load_price_model()
    
    if model is not None:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("Property Details")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                street = st.text_input("Street Address", placeholder="123 Main St")
                city = st.text_input("City", placeholder="Los Angeles")
                bedrooms = st.number_input("Number of Bedrooms", min_value=0, max_value=20, value=3)
                bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=20, value=2)
                house_area = st.number_input("House Area (sq ft)", min_value=100, max_value=50000, value=2000)
            
            with col_b:
                state = st.selectbox("State", options=[
                    'CA', 'NY', 'TX', 'FL', 'WA', 'MA', 'NJ', 'VA', 'MD', 'CO',
                    'OR', 'NV', 'AZ', 'NC', 'GA', 'IL', 'OH', 'PA', 'MI', 'TN'
                ])
                zip_code = st.text_input("ZIP Code", placeholder="90210")
                age = st.number_input("Property Age (years)", min_value=0, max_value=200, value=10)
                lot_area = st.number_input("Lot Area (acres)", min_value=0.01, max_value=100.0, value=0.25, step=0.01)
        
        with col2:
            st.header("Prediction")
            
            if st.button("🔮 Predict Price", type="primary", use_container_width=True):
                if all([street, city, state, zip_code]):
                    input_data = {
                        'bed': bedrooms,
                        'bath': bathrooms,
                        'house_size': house_area,
                        'acre_lot': lot_area,
                        'age': age,
                        'state': state,
                        'zip_code': zip_code,
                        'city': city
                    }
                    
                    input_data = calculate_derived_features(input_data)
                    predicted_price = predict_price(model, input_data)
                    
                    st.success("Prediction Complete!")
                    st.metric("Estimated Price", f"${predicted_price:,.0f}")
                    
                    st.subheader("Price Range")
                    lower_bound = predicted_price * 0.85
                    upper_bound = predicted_price * 1.15
                    st.info(f"Expected range: ${lower_bound:,.0f} - ${upper_bound:,.0f}")
                    
                    st.subheader("Property Summary")
                    st.write(f"📍 **Address:** {street}, {city}, {state} {zip_code}")
                    st.write(f"🛏️ **Bedrooms:** {bedrooms}")
                    st.write(f"🛁 **Bathrooms:** {bathrooms}")
                    st.write(f"📐 **House Size:** {house_area:,} sq ft")
                    st.write(f"🌳 **Lot Size:** {lot_area} acres")
                    st.write(f"📅 **Age:** {age} years")
                    
                else:
                    st.error("Please fill in all required fields")
        
        st.markdown("---")
        st.markdown("**Note:** This prediction is based on machine learning analysis and should be used as an estimate only. Actual market prices may vary based on current market conditions, property condition, and other factors not captured in this model.")
    
    else:
        st.error("Unable to load the prediction model. Please ensure 'rfr_model.pkl' is available.")

# Investment Score Page
elif page == "📈 Investment Score":
    investment_model_data = load_investment_model()
    
    if investment_model_data is not None:
        model = investment_model_data['model']
        scaler = investment_model_data['scaler']
        label_encoders = investment_model_data['label_encoders']
        feature_names = investment_model_data['feature_names']
        
        def predict_investment_score(input_data):
            # Calculate additional features needed for investment score
            input_data['price_per_sqft'] = input_data['price'] / input_data['house_size']
            input_data['house_to_lot_ratio'] = input_data['house_size'] / (input_data['acre_lot'] * 43560)
            input_data['total_rooms'] = input_data['bed'] + input_data['bath']
            input_data['bed_to_bath_ratio'] = input_data['bed'] / (input_data['bath'] + 0.1)
            input_data['years_since_sale'] = np.random.uniform(0.5, 10)  # Variable value
            input_data['has_previous_sale'] = 1
            
            # More realistic price comparisons based on input
            state_prices = get_state_data()
            state_median = state_prices.get(input_data['state'], 350000)
            
            # For high-value markets like CA, adjust expectations
            if input_data['state'] == 'CA' and input_data['price'] > 1000000:
                # For luxury properties, use different benchmarks
                adjusted_median = state_median * 3  # CA luxury market adjustment
                input_data['price_vs_city_median'] = min(2.0, input_data['price'] / adjusted_median)
                input_data['sqft_premium'] = min(2.0, input_data['price_per_sqft'] / 800)  # $800/sqft as luxury baseline
            else:
                input_data['price_vs_city_median'] = input_data['price'] / state_median
                input_data['sqft_premium'] = input_data['price_per_sqft'] / (state_median / 2000)
            
            input_data['price_mean'] = state_median
            input_data['price_median'] = state_median * 0.9
            input_data['house_size_mean'] = 2000
            
            # Encode categorical features with better lot categorization
            state_encoded = label_encoders['state'].transform([input_data['state']])[0] if input_data['state'] in label_encoders['state'].classes_ else 0
            
            # Dynamic lot category based on actual lot size
            if input_data['acre_lot'] <= 0.25:
                lot_category = 'Small'
            elif input_data['acre_lot'] <= 0.5:
                lot_category = 'Medium'
            elif input_data['acre_lot'] <= 1:
                lot_category = 'Large'
            elif input_data['acre_lot'] <= 5:
                lot_category = 'XLarge'
            else:
                lot_category = 'Estate'
            
            lot_encoded = label_encoders['lot_size_category'].transform([lot_category])[0]
            
            # Dynamic price tier based on actual price
            if input_data['price'] < 200000:
                price_tier = 'Budget'
            elif input_data['price'] < 400000:
                price_tier = 'Economy'
            elif input_data['price'] < 700000:
                price_tier = 'Mid'
            elif input_data['price'] < 1200000:
                price_tier = 'Premium'
            else:
                price_tier = 'Luxury'
                
            tier_encoded = label_encoders['price_tier'].transform([price_tier])[0]
            
            # Create feature DataFrame with proper column names matching training
            feature_data = pd.DataFrame({
                'bed': [input_data['bed']],
                'bath': [input_data['bath']],
                'acre_lot': [input_data['acre_lot']],
                'house_size': [input_data['house_size']],
                'price_per_sqft': [input_data['price_per_sqft']],
                'house_to_lot_ratio': [input_data['house_to_lot_ratio']],
                'total_rooms': [input_data['total_rooms']],
                'bed_to_bath_ratio': [input_data['bed_to_bath_ratio']],
                'years_since_sale': [input_data['years_since_sale']],
                'has_previous_sale': [input_data['has_previous_sale']],
                'price_vs_city_median': [input_data['price_vs_city_median']],
                'sqft_premium': [input_data['sqft_premium']],
                'price_mean': [input_data['price_mean']],
                'price_median': [input_data['price_median']],
                'house_size_mean': [input_data['house_size_mean']],
                'state': [state_encoded],
                'lot_size_category': [lot_encoded],
                'price_tier': [tier_encoded]
            })
            
            # Ensure the feature order matches exactly what the model expects
            feature_data = feature_data[feature_names]
            
            # Scale the features
            feature_vector_scaled = scaler.transform(feature_data)
            investment_score = model.predict(feature_vector_scaled)[0]
            return investment_score
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("Property Investment Details")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                street = st.text_input("Street Address", placeholder="123 Main St", key="inv_street")
                city = st.text_input("City", placeholder="Los Angeles", key="inv_city")
                bedrooms = st.number_input("Number of Bedrooms", min_value=0, max_value=20, value=3, key="inv_bed")
                bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=20, value=2, key="inv_bath")
                house_area = st.number_input("House Area (sq ft)", min_value=100, max_value=50000, value=2000, key="inv_area")
                current_price = st.number_input("Current/Asking Price ($)", min_value=10000, max_value=10000000, value=500000, key="inv_price")
            
            with col_b:
                state = st.selectbox("State", options=[
                    'CA', 'NY', 'TX', 'FL', 'WA', 'MA', 'NJ', 'VA', 'MD', 'CO',
                    'OR', 'NV', 'AZ', 'NC', 'GA', 'IL', 'OH', 'PA', 'MI', 'TN'
                ], key="inv_state")
                zip_code = st.text_input("ZIP Code", placeholder="90210", key="inv_zip")
                lot_area = st.number_input("Lot Area (acres)", min_value=0.01, max_value=100.0, value=0.25, step=0.01, key="inv_lot")
        
        with col2:
            st.header("Investment Analysis")
            
            if st.button("📊 Analyze Investment", type="primary", use_container_width=True):
                if all([street, city, state, zip_code, current_price]):
                    input_data = {
                        'bed': bedrooms,
                        'bath': bathrooms,
                        'house_size': house_area,
                        'acre_lot': lot_area,
                        'price': current_price,
                        'state': state,
                        'zip_code': zip_code,
                        'city': city
                    }
                    
                    investment_score = predict_investment_score(input_data)
                    
                    st.success("Analysis Complete!")
                    
                    # Enhanced investment score calculation
                    price_per_sqft = current_price / house_area
                    
                    # Calculate market-aware investment metrics
                    size_efficiency = house_area / (bedrooms + bathrooms)
                    lot_utilization = house_area / (lot_area * 43560)
                    
                    # Market context scoring
                    if state == 'CA':
                        # California market expectations
                        if price_per_sqft < 600:
                            value_score = 90
                        elif price_per_sqft < 800:
                            value_score = 75
                        elif price_per_sqft < 1200:
                            value_score = 60
                        else:
                            value_score = 40
                    else:
                        # Other markets
                        state_prices = get_state_data()
                        expected_psf = state_prices.get(state, 350000) / 2000
                        if price_per_sqft < expected_psf * 0.8:
                            value_score = 90
                        elif price_per_sqft < expected_psf * 1.2:
                            value_score = 70
                        else:
                            value_score = 40
                    
                    # Property efficiency scoring
                    if size_efficiency > 400:
                        efficiency_score = 90
                    elif size_efficiency > 300:
                        efficiency_score = 75
                    elif size_efficiency > 200:
                        efficiency_score = 60
                    else:
                        efficiency_score = 40
                    
                    # Location premium (larger lots in dense areas = better)
                    if lot_area >= 0.5:
                        location_score = 85
                    elif lot_area >= 0.25:
                        location_score = 70
                    else:
                        location_score = 55
                    
                    # Bedroom/bathroom ratio optimization
                    bed_bath_ratio = bedrooms / bathrooms
                    if 1.0 <= bed_bath_ratio <= 1.5:
                        layout_score = 85
                    elif 1.5 < bed_bath_ratio <= 2.0:
                        layout_score = 75
                    else:
                        layout_score = 60
                    
                    # Calculate enhanced investment score
                    enhanced_score = (value_score * 0.4 + efficiency_score * 0.25 + 
                                    location_score * 0.2 + layout_score * 0.15)
                    
                    # Blend with ML prediction (giving more weight to enhanced calculation)
                    raw_ml_score = max(0, min(100, investment_score * 100))
                    final_score = (enhanced_score * 0.7 + raw_ml_score * 0.3)
                    
                    st.metric("Investment Score", f"{final_score:.1f}/100")
                    
                    # Investment rating based on enhanced score
                    if final_score >= 80:
                        rating = "🟢 Excellent"
                        recommendation = "Strong investment opportunity with high potential returns"
                    elif final_score >= 65:
                        rating = "🟡 Good"
                        recommendation = "Solid investment with moderate potential"
                    elif final_score >= 50:
                        rating = "🟠 Fair"
                        recommendation = "Average investment opportunity, consider carefully"
                    else:
                        rating = "🔴 Poor"
                        recommendation = "High risk investment, proceed with caution"
                    
                    st.subheader("Investment Rating")
                    st.write(f"**Rating:** {rating}")
                    st.info(recommendation)
                    
                    st.subheader("Score Breakdown")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.write(f"🏷️ **Value Score:** {value_score:.0f}/100")
                        st.write(f"🏡 **Efficiency Score:** {efficiency_score:.0f}/100")
                    with col_b:
                        st.write(f"📍 **Location Score:** {location_score:.0f}/100")
                        st.write(f"🛏️ **Layout Score:** {layout_score:.0f}/100")
                    
                    st.subheader("Key Metrics")
                    st.write(f"💰 **Price per sq ft:** ${price_per_sqft:,.0f}")
                    st.write(f"🏠 **Total rooms:** {bedrooms + bathrooms}")
                    st.write(f"📏 **Size efficiency:** {size_efficiency:.0f} sq ft per room")
                    st.write(f"🌳 **Lot utilization:** {lot_utilization:.4f}")
                    st.write(f"⚖️ **Bed/Bath ratio:** {bed_bath_ratio:.1f}")
                    
                    st.subheader("Property Summary")
                    st.write(f"📍 **Address:** {street}, {city}, {state} {zip_code}")
                    st.write(f"💵 **Price:** ${current_price:,}")
                    st.write(f"🛏️ **Bedrooms:** {bedrooms}")
                    st.write(f"🛁 **Bathrooms:** {bathrooms}")
                    st.write(f"📐 **House Size:** {house_area:,} sq ft")
                    st.write(f"🌳 **Lot Size:** {lot_area} acres")
                    
                else:
                    st.error("Please fill in all required fields")
        
        st.markdown("---")
        st.markdown("**Note:** This investment score is based on machine learning analysis of market patterns and should be used for guidance only. Always conduct thorough due diligence and consult with real estate professionals before making investment decisions.")
    
    else:
        st.error("Unable to load the investment score model. Please ensure 'investment_score_model.pkl' is available.")
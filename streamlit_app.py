import streamlit as st
import pickle
import numpy as np
import sys

# Page config
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load model
try:
    model = pickle.load(open('random_forest_regression_model.pkl', 'rb'))
except Exception as e:
    st.error(f"Error loading model: {e}")
    sys.exit(1)

# Custom CSS for better styling
st.markdown("""
    <style>
        .main { max-width: 900px; margin: 0 auto; }
        h1 { color: #083d77; text-align: center; margin-bottom: 10px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 30px; font-size: 16px; }
        .result-box { padding: 20px; border-radius: 10px; text-align: center; margin-top: 20px; }
        .result-success { background-color: #d4edda; border: 1px solid #c3e6cb; color: #155724; }
        .result-error { background-color: #f8d7da; border: 1px solid #f5c6cb; color: #721c24; }
        .result-value { font-size: 36px; font-weight: bold; color: #083d77; margin: 10px 0; }
    </style>
""", unsafe_allow_html=True)

# Hero section
st.markdown("<h1>🚗 Used Car Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("""
    <div class="subtitle">
    Estimate your car's selling price using machine learning
    </div>
""", unsafe_allow_html=True)

# Info section
with st.expander("ℹ️ How it works", expanded=True):
    st.markdown("""
    **This app predicts the selling price of a used car in Indian Rupees (lakhs).**
    
    The model is trained using a Random Forest regressor on historical car listings.
    It considers:
    - **Vehicle age** (calculated from year)
    - **Showroom price** (original cost in lakhs)
    - **Kilometers driven** (total mileage)
    - **Owner count** (number of previous owners)
    - **Categorical features**: Fuel type, Seller type, and Transmission
    
    💡 **Tip**: Use realistic values for accurate estimates.
    """)

# Input form
st.subheader("Enter Vehicle Details")

col1, col2, col3 = st.columns(3)

with col1:
    year = st.number_input("Year of Manufacture", min_value=1990, max_value=2025, value=2016, step=1)

with col2:
    present_price = st.number_input("Showroom Price (In lakhs)", min_value=0.1, value=5.5, step=0.1)

with col3:
    kms_driven = st.number_input("Kilometers Driven", min_value=0, value=50000, step=1000)

col4, col5, col6 = st.columns(3)

with col4:
    owner = st.number_input("Previous Owners", min_value=0, max_value=10, value=0, step=1)

with col5:
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG"], index=0)

with col6:
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer"], index=0)

col7, col8 = st.columns(2)

with col7:
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"], index=0)

with col8:
    st.empty()  # Spacer

# Prediction logic
if st.button("Calculate Selling Price", type="primary", use_container_width=True):
    try:
        # Feature engineering to match model
        current_year = 2020
        no_year = current_year - year
        
        # Encode categorical features
        fuel_type_diesel = 1 if fuel_type.lower() == 'diesel' else 0
        fuel_type_petrol = 1 if fuel_type.lower() == 'petrol' else 0
        seller_type_individual = 1 if seller_type.lower() == 'individual' else 0
        transmission_manual = 1 if transmission.lower() == 'manual' else 0
        
        # Build feature vector matching model's expected order
        features = [
            present_price,
            kms_driven,
            owner,
            current_year,
            no_year,
            fuel_type_diesel,
            fuel_type_petrol,
            seller_type_individual,
            transmission_manual,
        ]
        
        # Make prediction
        prediction = model.predict([features])
        selling_price = round(float(prediction[0]), 2)
        
        # Calculate price range (±15% for confidence interval)
        margin = selling_price * 0.15
        price_min = round(selling_price - margin, 2)
        price_max = round(selling_price + margin, 2)
        
        # Display result
        if selling_price < 0:
            st.markdown(f"""
                <div class="result-box result-error">
                    <p>⚠️ Estimated selling price is negative</p>
                    <p>The model indicates this car may not be sellable with the given parameters.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-box result-success">
                    <p>✅ Estimated Selling Price</p>
                    <div class="result-value">₹{selling_price} <span style="font-size: 20px;">lakhs</span></div>
                    <p style="margin: 15px 0; font-size: 14px; color: #666;">
                        <strong>Estimated Range:</strong> ₹{price_min} – ₹{price_max} lakhs
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            # Summary with range
            st.info(f"""
            **Car Summary:**
            - Vehicle Age: {no_year} years
            - Showroom Price: ₹{present_price} lakhs
            - Kilometers: {kms_driven:,}
            - Fuel: {fuel_type} | Seller: {seller_type} | Transmission: {transmission}
            
            **Price Estimate:** ₹{selling_price} lakhs (Range: ₹{price_min}–₹{price_max} lakhs)
            """)
    
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #999; font-size: 12px;">
    Results are model estimates based on training data. Use as a guideline, not a definitive market price.
</div>
""", unsafe_allow_html=True)

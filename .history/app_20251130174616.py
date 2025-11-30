from flask import Flask, render_template, request, jsonify
import logging
import requests
import pickle
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
import sys
app = Flask(__name__)

# Load the trained model with error handling so startup shows clear diagnostics
try:
    model = pickle.load(open('random_forest_regression_model.pkl', 'rb'))
except Exception as e:
    # Print error and exit so user can see what failed when starting the app
    print("ERROR: unable to load model 'random_forest_regression_model.pkl':", e)
    sys.exit(1)

# Configure basic logging to stdout
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)
@app.route('/',methods=['GET'])
def Home():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    """Simple health check endpoint."""
    return jsonify(status='ok')


standard_to = StandardScaler()
@app.route("/predict", methods=['POST'])
def predict():
    Fuel_Type_Diesel=0
    if request.method == 'POST':
        # Log incoming form for debugging
        try:
            logger.info('Predict request received: %s', dict(request.form))
        except Exception:
            logger.exception('Failed to log incoming request form')
        Year_input = int(request.form['Year'])
        Present_Price=float(request.form['Present_Price'])
        Kms_Driven=int(request.form['Kms_Driven'])
        Owner=int(request.form['Owner'])
        # Normalise fuel input: model expects two flags (Fuel_Type_Diesel, Fuel_Type_Petrol)
        Fuel_Type_Input = request.form.get('Fuel_Type_Petrol','').strip().lower()
        if Fuel_Type_Input == 'petrol':
            Fuel_Type_Petrol = 1
            Fuel_Type_Diesel = 0
        elif Fuel_Type_Input == 'diesel':
            Fuel_Type_Petrol = 0
            Fuel_Type_Diesel = 1
        else:
            # CNG/LPG/other -> both flags 0 (encoded as neither petrol nor diesel)
            Fuel_Type_Petrol = 0
            Fuel_Type_Diesel = 0
        # feature engineering to match training pipeline
        current_year = 2020
        no_year = current_year - Year_input
        Seller_Type_Individual=request.form['Seller_Type_Individual']
        if(Seller_Type_Individual=='Individual'):
            Seller_Type_Individual=1
        else:
            Seller_Type_Individual=0	
        Transmission_Input = request.form.get('Transmission_Mannual','').strip().lower()
        if Transmission_Input in ('mannual','manual'):
            Transmission_Mannual = 1
        else:
            Transmission_Mannual = 0
        # Build feature vector to match model's expected feature order:
        # ['Present_Price','Kms_Driven','Owner','Current Year','no_year',
        #  'Fuel_Type_Diesel','Fuel_Type_Petrol','Seller_Type_Individual','Transmission_Manual']
        features = [
            Present_Price,
            Kms_Driven,
            Owner,
            current_year,
            no_year,
            Fuel_Type_Diesel,
            Fuel_Type_Petrol,
            Seller_Type_Individual,
            Transmission_Mannual,
        ]
        try:
            prediction=model.predict([features])
            output=round(float(prediction[0]),2)
        except Exception as e:
            logger.exception('Prediction failed')
            return render_template('index.html', prediction_text=f'Prediction error: {e}')
        if output<0:
            msg = "Estimated selling price is negative — the model indicates the car may not be sellable."
            return render_template('index.html', prediction_text=msg)
        else:
            # Return both a formatted value and a message for richer UI
            formatted = f"{output:.2f}"
            msg = f"Estimated Selling Price: ₹{formatted} lakhs"
            return render_template('index.html', prediction_text=msg, prediction_value=formatted)
    else:
        return render_template('index.html')

if __name__=="__main__":
    # Bind to 0.0.0.0 so the app is accessible from other devices on the LAN
    app.run(debug=True, host='0.0.0.0', port=5000)


from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("house_price_model.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:
        area = float(request.form['area'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        floors = int(request.form['floors'])
        yearbuilt = int(request.form['yearbuilt'])

        location = request.form['location']
        condition = request.form['condition']
        garage = request.form['garage']

        # One-Hot Encoding
        location_rural = 1 if location == "Rural" else 0
        location_suburban = 1 if location == "Suburban" else 0
        location_urban = 1 if location == "Urban" else 0

        condition_fair = 1 if condition == "Fair" else 0
        condition_good = 1 if condition == "Good" else 0
        condition_poor = 1 if condition == "Poor" else 0

        garage_yes = 1 if garage == "Yes" else 0

        input_data = pd.DataFrame({
            "Id": [0],  # Remove if Id wasn't used during training
            "Area": [area],
            "Bedrooms": [bedrooms],
            "Bathrooms": [bathrooms],
            "Floors": [floors],
            "YearBuilt": [yearbuilt],
            "Location_Rural": [location_rural],
            "Location_Suburban": [location_suburban],
            "Location_Urban": [location_urban],
            "Condition_Fair": [condition_fair],
            "Condition_Good": [condition_good],
            "Condition_Poor": [condition_poor],
            "Garage_Yes": [garage_yes]
        })

        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"Estimated House Price: ₹ {prediction:,.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
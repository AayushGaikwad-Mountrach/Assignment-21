
# ============================================================
# SESSION 21 - AIML ASSIGNMENT
# Ford Car Price Prediction using Streamlit
# ============================================================

# ============================================================
# Q1. Setup and Libraries
# ============================================================

# Streamlit is used to create the interactive web application.
import streamlit as st

# Pandas is used for creating and manipulating DataFrames.
import pandas as pd

# Joblib is used to load the trained machine learning model
# and preprocessing objects saved as .pkl files.
import joblib


# ============================================================
# Q2. Loading Model and Preprocessing Objects
# ============================================================

# Load the trained Linear Regression model.
model = joblib.load("LR_model.pkl")

# Load the StandardScaler used during model training.
scaler = joblib.load("scaler.pkl")

# Load the encoded column names used during training.
encoded_columns = joblib.load("columns.pkl")


# ============================================================
# Q3. Page Configuration
# ============================================================

# Configure the Streamlit page.
# centered layout keeps the application simple and easy to read.
st.set_page_config(
    page_title="Ford Car Price Predictor",
    layout="centered"
)


# ============================================================
# Q4. Title and Description
# ============================================================

st.title("🚗 Ford Car Price Predictor")

st.write(
    "Enter the car details below to predict its selling price."
)


# ============================================================
# Q5. Numerical Input Fields
# ============================================================

year = st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2026,
    value=2018,
    step=1
)

mileage = st.number_input(
    "Mileage",
    min_value=0,
    max_value=500000,
    value=50000,
    step=1000
)

tax = st.number_input(
    "Road Tax (£)",
    min_value=0,
    max_value=1000,
    value=150,
    step=10
)

mpg = st.number_input(
    "MPG",
    min_value=1.0,
    max_value=200.0,
    value=50.0,
    step=0.1
)

engine_size = st.number_input(
    "Engine Size",
    min_value=0.5,
    max_value=10.0,
    value=1.5,
    step=0.1
)


# ============================================================
# Q6. Categorical Input using Dropdowns
# ============================================================

# selectbox restricts users to predefined options.
# This reduces spelling mistakes and keeps input consistent
# with the categories used during model training.

transmission = st.selectbox(
    "Transmission",
    ["Automatic", "Manual", "Semi-Auto"]
)

fuel_type = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
)


# ============================================================
# Q7. Text Input and Predict Button
# ============================================================

car_model = st.text_input(
    "Car Model",
    placeholder="Example: Fiesta"
)

predict_button = st.button("🔮 Predict Price")


# ============================================================
# Q8. Creating Input DataFrame & Encoding
# ============================================================

if predict_button:

    try:

        # Check whether the user entered a car model.
        if car_model.strip() == "":
            st.warning("Please enter the car model name.")
            st.stop()

        # Create a DataFrame from user inputs.
        input_data = pd.DataFrame({
            "year": [year],
            "mileage": [mileage],
            "tax": [tax],
            "mpg": [mpg],
            "engineSize": [engine_size],
            "model": [car_model],
            "transmission": [transmission],
            "fuelType": [fuel_type]
        })

        # Perform One-Hot Encoding for categorical columns.
        input_encoded = pd.get_dummies(
            input_data,
            columns=["model", "transmission", "fuelType"]
        )

        # Align input columns with the columns used during training.
        # Missing training columns are filled with 0.
        input_encoded = input_encoded.reindex(
            columns=encoded_columns,
            fill_value=0
        )


        # ========================================================
        # Q9. Feature Scaling and Prediction
        # ========================================================

        # Numerical columns that were scaled during model training.
        numerical_columns = [
            "year",
            "mileage",
            "tax",
            "mpg",
            "engineSize"
        ]

        # Identify which numerical columns are present.
        columns_to_scale = [
            column
            for column in numerical_columns
            if column in input_encoded.columns
        ]

        # Apply the previously trained StandardScaler.
        if columns_to_scale:
            input_encoded[columns_to_scale] = scaler.transform(
                input_encoded[columns_to_scale]
            )

        # Make prediction using the trained model.
        prediction = model.predict(input_encoded)

        # Get the predicted price.
        predicted_price = prediction[0]

        # Display the predicted price.
        st.success(
            f"💰 Predicted Selling Price: £{predicted_price:,.2f}"
        )


    # ========================================================
    # Q10. Error Handling
    # ========================================================

    except FileNotFoundError:
        st.error(
            "Required model files were not found. "
            "Make sure LR_model.pkl, scaler.pkl and columns.pkl "
            "are present in the same folder as app.py."
        )

    except Exception as e:
        st.error(
            f"An error occurred while making the prediction: {e}"
        )

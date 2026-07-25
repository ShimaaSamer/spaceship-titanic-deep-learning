from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf


# =====================================================
# Flask App
# =====================================================

app = Flask(__name__)


# =====================================================
# Load Saved Model and Preprocessor
# =====================================================

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "spaceship_dnn_adamw_bn.keras"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR,
    "model",
    "preprocessor.pkl"
)

FEATURE_COLS_PATH = os.path.join(
    BASE_DIR,
    "model",
    "feature_cols.pkl"
)

MISSING_COLS_PATH = os.path.join(
    BASE_DIR,
    "model",
    "missing_cols.pkl"
)


model = tf.keras.models.load_model(MODEL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)
feature_cols = joblib.load(FEATURE_COLS_PATH)
missing_cols = joblib.load(MISSING_COLS_PATH)


# =====================================================
# Feature Engineering Function
# =====================================================

def create_features(data):

    df = pd.DataFrame([data])


    # ---------------------------------------------
    # Group Features
    # ---------------------------------------------

    # For a single passenger, default GroupSize = 1
    df["GroupSize"] = 1

    # ---------------------------------------------
    # Cabin Features
    # ---------------------------------------------

    if pd.notna(df["Cabin"].iloc[0]) and df["Cabin"].iloc[0] != "":

        cabin_parts = df["Cabin"].iloc[0].split("/")

        if len(cabin_parts) == 3:

            df["Deck"] = cabin_parts[0]

            try:
                df["CabinNumber"] = float(cabin_parts[1])
            except:
                df["CabinNumber"] = np.nan

            df["Side"] = cabin_parts[2]

        else:

            df["Deck"] = np.nan
            df["CabinNumber"] = np.nan
            df["Side"] = np.nan

    else:

        df["Deck"] = np.nan
        df["CabinNumber"] = np.nan
        df["Side"] = np.nan

    # ---------------------------------------------
    # Spending Features
    # ---------------------------------------------

    spending_cols = [
        "RoomService",
        "FoodCourt",
        "ShoppingMall",
        "Spa",
        "VRDeck"
    ]

    # Convert spending columns to numbers
    for col in spending_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Missing Spending Count
    df["MissingSpendingCount"] = (
        df[spending_cols].isna().sum(axis=1)
    )

    # Total Spending
    df["TotalSpending"] = (
        df[spending_cols]
        .fillna(0)
        .sum(axis=1)
    )

    # Has Spending
    df["HasSpending"] = (
        df["TotalSpending"] > 0
    ).astype(int)

    # ---------------------------------------------
    # Family Features
    # ---------------------------------------------

    name = df["Name"].iloc[0]

    if pd.notna(name) and name != "":

        family_name = str(name).split()[-1]

        df["FamilyName"] = family_name

        # Since we don't know the complete dataset
        # we use default FamilySize = 1
        df["FamilySize"] = 1

        df["FamilyNameMissing"] = 0

    else:

        df["FamilyName"] = np.nan

        df["FamilySize"] = 1

        df["FamilyNameMissing"] = 1

    # ---------------------------------------------
    # Missing Indicators
    # ---------------------------------------------

    df["AgeMissing"] = (
        df["Age"].isna()
    ).astype(int)

    df["VIPMissing"] = (
        df["VIP"].isna()
    ).astype(int)

    df["CryoSleepMissing"] = (
        df["CryoSleep"].isna()
    ).astype(int)

    for col in spending_cols:

        df[col + "_Missing"] = (
            df[col].isna()
        ).astype(int)

    df["CabinMissing"] = (
        df["Cabin"].isna()
    ).astype(int)

    # ---------------------------------------------
    # Select Model Features
    # ---------------------------------------------

    X = df[feature_cols].copy()

    return X


# =====================================================
# Home Page
# =====================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None
    passenger_data = None

    if request.method == "POST":

        try:

            # -----------------------------------------
            # Get Data From Form
            # -----------------------------------------

            data = {

                "HomePlanet":
                request.form.get("HomePlanet"),

                "CryoSleep":
                request.form.get("CryoSleep") == "True",

                "Cabin":
                request.form.get("Cabin"),

                "Destination":
                request.form.get("Destination"),

                "Age":
                float(request.form.get("Age")),

                "VIP":
                request.form.get("VIP") == "True",

                "RoomService":
                float(request.form.get("RoomService") or 0),

                "FoodCourt":
                float(request.form.get("FoodCourt") or 0),

                "ShoppingMall":
                float(request.form.get("ShoppingMall") or 0),

                "Spa":
                float(request.form.get("Spa") or 0),

                "VRDeck":
                float(request.form.get("VRDeck") or 0),

                "Name":
                request.form.get("Name")

            }

            passenger_data = data

            # -----------------------------------------
            # Feature Engineering
            # -----------------------------------------

            X = create_features(data)

            # -----------------------------------------
            # Preprocessing
            # -----------------------------------------

            X_processed = preprocessor.transform(X)

            # -----------------------------------------
            # Prediction
            # -----------------------------------------

            prediction_probability = model.predict(
                X_processed,
                verbose=0
            )[0][0]

            probability = round(
                float(prediction_probability) * 100,
                2
            )

            # -----------------------------------------
            # Final Prediction
            # -----------------------------------------

            if prediction_probability >= 0.5:

                prediction = "Transported"

            else:

                prediction = "Not Transported"

        except Exception as e:

            prediction = f"Error: {str(e)}"

    return render_template(
        "index.html",

        prediction=prediction,

        probability=probability,

        passenger_data=passenger_data
    )


# =====================================================
# Run Application
# =====================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
# app/streamlit_app.py
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load trained model
model = joblib.load("models/best_model.pkl")

st.title("🏠 Airbnb Price Prediction App")
st.write("Enter property details below to predict the price.")

# --- User Inputs ---
neighbourhood = st.text_input("Neighbourhood (e.g., Manhattan)")
property_type = st.selectbox("Property Type", ["Apartment", "House", "Condominium", "Loft"])
room_type = st.selectbox("Room Type", ["Entire home/apt", "Private room", "Shared room", "Hotel room"])
accommodates = st.slider("Number of Guests (Accommodates)", 1, 10, 2)
bathrooms = st.slider("Number of Bathrooms", 1, 5, 1)
bedrooms = st.slider("Number of Bedrooms", 1, 5, 1)

# --- Preprocessing to match train_model.py ---
def preprocess_input(df_input):
    # Numeric columns
    numeric_cols = ["accommodates", "bathrooms", "bedrooms"]
    for col in numeric_cols:
        df_input[col] = df_input[col].fillna(df_input[col].median())
    
    # Categorical columns
    low_card_cols = ["property_type", "room_type", "neighbourhood"]  # match your train_model.py low-card cols
    high_card_cols = []  # if you had any high-cardinality, include here

    # One-hot encode low-card
    df_low_card = pd.get_dummies(df_input[low_card_cols], drop_first=True)

    # Label encode high-card (if any)
    df_high_card = pd.DataFrame()
    for col in high_card_cols:
        le = LabelEncoder()
        df_high_card[col] = le.fit_transform(df_input[col])

    # Combine all
    df_final = pd.concat([df_input[numeric_cols], df_low_card, df_high_card], axis=1)
    
    return df_final

# Collect input into dataframe
input_df = pd.DataFrame([{
    "neighbourhood": neighbourhood,
    "property_type": property_type,
    "room_type": room_type,
    "accommodates": accommodates,
    "bathrooms": bathrooms,
    "bedrooms": bedrooms
}])

# Preprocess input
input_processed = preprocess_input(input_df)

# Align columns with training data (important!)
# Load training columns from model or define manually
train_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else input_processed.columns
for col in train_cols:
    if col not in input_processed.columns:
        input_processed[col] = 0  # add missing dummy columns
input_processed = input_processed[train_cols]  # reorder columns

# Predict
if st.button("Predict Price"):
    try:
        prediction = model.predict(input_processed)[0]
        st.success(f"💰 Predicted Price: ${prediction:.2f} per night")
    except Exception as e:
        st.error("Error in prediction. Check feature preprocessing.")
        st.write(e)
joblib.dump(model, "models/best_model.pkl")
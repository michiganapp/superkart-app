import streamlit as st
import pandas as pd
import joblib

# Load the model directly so it works standalone on Streamlit Cloud
model = joblib.load('superkart_model.pkl')

st.title("SuperKart Sales Predictor")

# Input fields
product_weight = st.number_input("Product Weight", min_value=0.0)
product_sugar_content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
product_allocated_area = st.number_input("Product Allocated Area", min_value=0.0)
product_type = st.selectbox("Product Type", ["Frozen Foods", "Dairy", "Meat", "Snack Foods"])
product_mrp = st.number_input("Product MRP", min_value=0.0)
store_establishment_year = st.number_input("Store Establishment Year", min_value=1980)
store_size = st.selectbox("Store Size", ["Small", "Medium", "High"])
store_location_city_type = st.selectbox("City Type", ["Tier 1", "Tier 2", "Tier 3"])
store_type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Grocery Store", "Supermarket Type3"])

if st.button("Predict Sales"):
    data = {
        "Product_Weight": product_weight,
        "Product_Sugar_Content": product_sugar_content,
        "Product_Allocated_Area": product_allocated_area,
        "Product_Type": product_type,
        "Product_MRP": product_mrp,
        "Store_Establishment_Year": store_establishment_year,
        "Store_Size": store_size,
        "Store_Location_City_Type": store_location_city_type,
        "Store_Type": store_type
    }
    
    # Predict directly using the loaded model
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    st.success(f"Predicted Sales: {prediction:.2f}")

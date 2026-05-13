import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model

# --- PAGE CONFIG ---
st.set_page_config(page_title="FinTech AI Predictor", layout="wide")

# --- LOAD ASSETS ---
@st.cache_resource
def load_assets():
    # Loading the model and scaler you exported from Colab
    model = load_model('stock_model.h5')
    scaler = joblib.load('scaler.gz')
    return model, scaler

try:
    model, scaler = load_assets()
    st.sidebar.success("✅ Model & Scaler Loaded Successfully")
except Exception as e:
    st.sidebar.error(f"❌ Error loading model files: {e}")
    st.stop()

# --- USER INTERFACE ---
st.title("📈 Stock Price Prediction & Decision Support")
st.markdown("Upload a CSV file from the **Huge Stock Market Dataset** to generate AI forecasts.")

uploaded_file = st.file_uploader("Upload Stock CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # Let user pick the column (handles 'Close', 'Price', or 'Adj Close')
    cols = df.columns.tolist()
    target_col = st.selectbox("Select the column to predict:", cols, index=cols.index('Close') if 'Close' in cols else 0)

    # Preprocessing
    data_values = df[[target_col]].values
    
    if len(data_values) < 60:
        st.error("Insufficient data! This model requires at least 60 historical days.")
    else:
        # Scale the input data using the LOADED scaler
        scaled_data = scaler.transform(data_values)
        
        # Prepare the last 60 days for the LSTM
        last_60_days = scaled_data[-60:].reshape(1, 60, 1)
        
        # --- PREDICTION ---
        with st.spinner('AI is analyzing patterns...'):
            prediction_scaled = model.predict(last_60_days)
            prediction = scaler.inverse_transform(prediction_scaled)
            final_price = prediction[0][0]

        # --- RESULTS DISPLAY ---
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.metric(label="Predicted Next Closing Price", value=f"${final_price:.2f}")
            
            # Simple Decision Support Logic
            last_actual_price = data_values[-1][0]
            price_diff = final_price - last_actual_price
            
            if price_diff > 0:
                st.success(f"🔼 Potential Gain: ${price_diff:.2f}")
                st.info("Decision Suggestion: **BUY / HOLD**")
            else:
                st.warning(f"🔽 Potential Drop: ${abs(price_diff):.2f}")
                st.info("Decision Suggestion: **SELL / AVOID**")

        with col2:
            # Visualization
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df.index[-100:], data_values[-100:], label="Recent History", color="#1f77b4")
            
            # Plot the predicted point
            next_day = len(df)
            ax.scatter(next_day, final_price, color='red', label="AI Prediction", zorder=5)
            
            ax.set_title(f"{target_col} Price Trend & Forecast")
            ax.legend()
            st.pyplot(fig)

else:
    st.info("👋 Welcome! Please upload a CSV file from your dataset to begin.")
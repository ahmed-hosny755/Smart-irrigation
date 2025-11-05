import streamlit as st
import numpy as np
import joblib

# تحميل الموديلات
reg_model = joblib.load("regression_model.pkl")
cls_model = joblib.load("classification_model.pkl")
le = joblib.load("label_encoder.pkl")

st.title("💧 Smart Irrigation Prediction System")
st.markdown("### أدخل بيانات النبات لمعرفة إذا كان يحتاج ري وكمية المياه المطلوبة")

temperature = st.slider("Temperature (°C)", 5.0, 50.0, 25.0)
humidity = st.slider("Humidity (%)", 10.0, 100.0, 50.0)
soil_moisture = st.slider("Soil Moisture (%)", 0.0, 100.0, 30.0)
plant_type = st.selectbox("Plant Type", le.classes_)

if st.button("Predict"):
    plant_encoded = le.transform([plant_type])[0]
    features = np.array([[temperature, humidity, soil_moisture, plant_encoded]])

    water_required = reg_model.predict(features)[0]
    needs_watering = cls_model.predict(features)[0]

    st.subheader("🔹 النتيجة:")
    st.write(f"**هل يحتاج ري؟** {'نعم 💧' if needs_watering == 1 else 'لا ✅'}")
    st.write(f"**كمية المياه المقترحة:** {water_required:.2f} لتر/يوم")


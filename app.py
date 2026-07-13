# ==========================================
# Maternal Health Risk Prediction App
# Developed by: Bilyaminu Khalil
# ==========================================

# Import the required libraries
import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Maternal Health Risk Prediction",
    page_icon="🩺",
    layout="wide"
)
# Load the trained Random Forest model
model = joblib.load("maternal_health_model.pkl")
# Sidebar
st.sidebar.title("🩺 Maternal Health")

st.sidebar.markdown("""
### About this App

This application predicts maternal health risk using a Random Forest Machine Learning model.

### Clinical Indicators
- Age
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Blood Sugar
- Body Temperature
- Heart Rate

Developed by:
Khalil Bilyaminu
""")
# ------------------------------------------
# Page Title
# ------------------------------------------
st.title("🏥 Maternal Health Risk Prediction System")

st.markdown("""
Welcome to the **Maternal Health Risk Prediction System**.

This application uses a **Random Forest Machine Learning model** to predict whether a pregnant woman is at **Low Risk, Mid Risk, or High Risk** based on six clinical indicators.

👩‍⚕️ Please enter the patient's details below and click **Predict Risk**.
""")

# ------------------------------------------
# User Inputs
# ------------------------------------------

# Input Section
st.header("📝 Enter Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (Years)", min_value=10, max_value=70, value=25)
    sbp = st.number_input("Systolic Blood Pressure (mmHg)", value=120)
    dbp = st.number_input("Diastolic Blood Pressure (mmHg)", value=80)

with col2:
    bs = st.number_input("Blood Sugar (mmol/L)", value=6.5)
    temp = st.number_input("Body Temperature (°F)", value=98.6)
    hr = st.number_input("Heart Rate (bpm)", value=80)
# ------------------------------------------
# Prediction
# ------------------------------------------

if st.button("🔍 Predict Risk"):

    # Arrange the patient's information
    patient = np.array([[age, sbp, dbp, bs, temp, hr]])

    # Predict the risk level
    prediction = model.predict(patient)[0]
    # Calculate prediction probabilities
    probabilities = model.predict_proba(patient)

    # Get the highest probability as the confidence score
    confidence = probabilities.max() * 100
    # Get the probability for each risk class
    class_probabilities = probabilities[0] * 100

    # Convert prediction to lowercase
    prediction = str(prediction).lower()

    st.markdown("---")
    st.subheader("🩺 Prediction Result")
    st.metric(
        label="Prediction Confidence",
        value=f"{confidence:.2f}%"
    )
    st.subheader("Prediction Probabilities")

    st.write(f"🔴 High Risk: **{class_probabilities[0]:.2f}%**")
    st.progress(class_probabilities[0] / 100)

    st.write(f"🟢 Low Risk: **{class_probabilities[1]:.2f}%**")
    st.progress(class_probabilities[1] / 100)

    st.write(f"🟡 Mid Risk: **{class_probabilities[2]:.2f}%**")
    st.progress(class_probabilities[2] / 100)
    if prediction == "low risk":
        st.success("🟢 LOW RISK")

        st.info("""
### Recommendation

✅ Continue routine antenatal care.

✅ Maintain a healthy diet.

✅ Attend all scheduled antenatal clinic visits.

✅ Monitor blood pressure regularly.
""")

    elif prediction == "mid risk":
        st.warning("🟡 MID RISK")

        st.warning("""
### Recommendation

• Increase antenatal monitoring.

• Monitor blood pressure and blood sugar regularly.

• Consult your healthcare provider if symptoms worsen.
""")

    elif prediction == "high risk":
        st.error("🔴 HIGH RISK")

        st.error("""
### Recommendation

⚠️ Immediate medical evaluation is recommended.

⚠️ Close maternal monitoring is required.

⚠️ Refer to an obstetrician or specialist.

⚠️ Seek emergency care if severe symptoms develop.
""")
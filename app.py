import streamlit as st
import joblib
import numpy as np
model=joblib.load("model/heart_disease_model.pkl")
scaler=joblib.load("model/scaler.pkl")
st.title("Heart Disease Prediction System")
st.write("Enter patient details to predict heart disease.")
st.subheader("Patient Information")
col1,col2=st.columns(2)
# Input 1 : Age
with col1:
    age=st.number_input(
        "Age",
        min_value=1,
        max_value=100
    )
    st.write("Age entered:",age)
# Input 2 : Sex
with col2:
    sex=st.selectbox(
        "Sex",
        [0,1],
        format_func=lambda x:"Female" if x==0 else "Male"
        )
    st.write("Sex selected:",sex)
# Input 3 : Chest Pain Type
with col1:
    chest_pain=st.number_input(
        "Chest Pain Type",
        min_value=1,
        max_value=4
        )
    st.write("Chest Pain Type:",chest_pain)
# Input 4 : Resting Blood Pressure
with col2:
    resting_bp=st.number_input(
        "Resting Blood Pressure",
        min_value=0,
        max_value=250
        )
    st.write("Resting Blood Pressure:",resting_bp)
# Input 5 : Cholesterol
with col1:
    cholesterol=st.number_input(
        "Cholesterol",
        min_value=0,
        max_value=700
        )
    st.write("Cholesterol:",cholesterol)
# Input 6 : Fasting Blood Sugar
with col2:
    fasting_bs=st.selectbox(
        "Fasting Blood Sugar",
        [0,1]
        )
    st.write("Fasting Blood Sugar:",fasting_bs)
# Input 7 : Resting ECG
with col1:
    resting_ecg=st.number_input(
        "Resting ECG",
        min_value=0,
        max_value=2
    )
    st.write("Resting ECG:",resting_ecg)
# Input 8 : Maximum Heart Rate
with col2:
    max_hr=st.number_input(
        "Maximum Heart Rate",
        min_value=50,
        max_value=250
        )
    st.write("Maximum Heart Rate:",max_hr)
# Input 9 : Exercise Angina
with col1:
    exercise_angina=st.selectbox(
        "Exercise Angina",
        [0,1]
        )
    st.write("Exercise Angina:",exercise_angina)
# Input 10 : Oldpeak
with col2:
    oldpeak=st.number_input(
        "Oldpeak",
        min_value=0.0,
        max_value=10.0,
        step=0.1
        )
    st.write("Oldpeak:",oldpeak)
# Input 11 : ST Slope
with col1:
    st_slope=st.number_input(
        "ST Slope",
        min_value=0,
        max_value=2
        )
    st.write("ST Slope:",st_slope)
# Prediction Button
st.subheader("Prediction Result")
if st.button("Predict"):
    input_data=[[
        age,
        sex,
        chest_pain,
        resting_bp,
        cholesterol,
        fasting_bs,
        resting_ecg,
        max_hr,
        exercise_angina,
        oldpeak,
        st_slope
    ]]
    prediction=model.predict(input_data)
    #if prediction[0]==1:
    #    st.error("⚠️Heart Disease Detected")
    #else:
    #    st.success("✅No Heart Disease Detected")
    probability=model.predict_proba(input_data)
    confidence=probability[0][prediction[0]]*100
    if prediction[0]==1:
        st.error("⚠️Heart Disease Detected")
        st.write(f"Model Confidence:{confidence:.2f}%")
        st.warning(
            "Please consult a healthcare professional for proper evaluation"
        )
    else:
        st.success("✅No Heart Disease Detected")
        st.write(f"Model Confidence:{confidence:.2f}%")
        st.info(
            "This prediction is based on the provided patient information")
# Sidebar

st.sidebar.title("About Project")
st.sidebar.write(
    """
    **Heart Disease Prediction System**

    Machine Learning Model:
    Random Forest

    Dataset:
    Heart Disease Dataset

    Model Accuracy:
    88%

    Developed using:
    - Python
    - Scikit-learn
    - Streamlit
    """
)
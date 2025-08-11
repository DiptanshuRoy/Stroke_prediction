import streamlit as st
import joblib
import numpy as np
import os

MODEL_PATH = "../model/rf_model.pkl"
FEATURE_PATH = "../model/feature_names.pkl"

# Check if required files exist
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file '{MODEL_PATH}' not found. Please upload it or check the path.")
    st.stop()

if not os.path.exists(FEATURE_PATH):
    st.error(f"Feature names file '{FEATURE_PATH}' not found. Please upload it or check the path.")
    st.stop()

# Load model and feature names
with open(MODEL_PATH, "rb") as f:
    model = joblib.load(f)

with open(FEATURE_PATH, "rb") as f:
    feature_names = joblib.load(f)  # Should be a list of strings

st.success("Model and features loaded successfully!")

st.title('Stroke Prediction')
st.write('This app predicts the risk of stroke based on user input.')

# Collect inputs
user_inputs = {}

# Basic features
user_inputs['age'] = st.number_input('Age', min_value=0, max_value=120, value=30)
user_inputs['hypertension'] = st.radio('Hypertension', options=[0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
user_inputs['heart_disease'] = st.radio('Heart Disease', options=[0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
user_inputs['avg_glucose_level'] = st.number_input('Average Glucose Level', min_value=0.0, max_value=450.0, value=100.0)
bmi_value = st.number_input('BMI', min_value=10.0, max_value=50.0, value=25.0)
user_inputs['bmi'] = bmi_value

# Gender (one-hot encoded)
gender = st.selectbox('Gender', options=['Male', 'Female', 'Other'])
user_inputs['gender_Male'] = 1 if gender == 'Male' else 0
user_inputs['gender_Other'] = 1 if gender == 'Other' else 0

# Ever married (one-hot encoded)
ever_married = st.radio('Ever Married', options=['No', 'Yes'])
user_inputs['ever_married_Yes'] = 1 if ever_married == 'Yes' else 0

# Work type (one-hot encoded) - matching exact model features
work_type = st.selectbox(
    'Work Type',
    options=['Never_worked', 'Private', 'Self-employed', 'children', 'Govt_job']
)
user_inputs['work_type_Never_worked'] = 1 if work_type == 'Never_worked' else 0
user_inputs['work_type_Private'] = 1 if work_type == 'Private' else 0
user_inputs['work_type_Self-employed'] = 1 if work_type == 'Self-employed' else 0
user_inputs['work_type_children'] = 1 if work_type == 'children' else 0

# Residence type (one-hot encoded)
residence_type = st.radio('Residence Type', options=['Rural', 'Urban'])
user_inputs['Residence_type_Urban'] = 1 if residence_type == 'Urban' else 0

# Smoking status (one-hot encoded) - matching exact model features
smoking_status = st.selectbox(
    'Smoking Status',
    options=['formerly smoked', 'never smoked', 'smokes', 'unknown']
)
user_inputs['smoking_status_formerly smoked'] = 1 if smoking_status == 'formerly smoked' else 0
user_inputs['smoking_status_never smoked'] = 1 if smoking_status == 'never smoked' else 0
user_inputs['smoking_status_smokes'] = 1 if smoking_status == 'smokes' else 0

# BMI categories (one-hot encoded)
# Standard BMI categories: underweight < 18.5, normal 18.5-24.9, overweight 25-29.9, obese >= 30
user_inputs['bmi_underweight'] = 1 if bmi_value < 18.5 else 0
user_inputs['bmi_overweight'] = 1 if 25 <= bmi_value < 30 else 0
user_inputs['bmi_obese'] = 1 if bmi_value >= 30 else 0

# Interaction features - these likely need to be calculated based on your model training
# You'll need to check how these were created in your original model training
# Common interactions might be age*bmi, glucose*age, etc.
# For now, I'm making educated guesses - you should replace these with the actual calculations
user_inputs['interaction1'] = user_inputs['age'] * user_inputs['bmi']  # age-bmi interaction
user_inputs['interaction2'] = user_inputs['avg_glucose_level'] * user_inputs['age']  # glucose-age interaction

# Debug: Show expected features vs available features
with st.expander("Debug Info - Feature Comparison"):
    st.write("Expected features from model:")
    st.write(feature_names)
    st.write("\nAvailable features from input:")
    st.write(list(user_inputs.keys()))
    
    missing_features = [feat for feat in feature_names if feat not in user_inputs.keys()]
    if missing_features:
        st.write(f"\nMissing features: {missing_features}")
    
    extra_features = [feat for feat in user_inputs.keys() if feat not in feature_names]
    if extra_features:
        st.write(f"\nExtra features: {extra_features}")

# Arrange input data according to feature order
try:
    input_data = np.array([user_inputs[feat] for feat in feature_names]).reshape(1, -1)
    
    # Prediction
    if st.button('Predict'):
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0]
        
        st.write(f"Prediction: {'⚠️ Stroke risk detected' if prediction[0] == 1 else '✅ No stroke risk detected'}")
        st.write(f"Probability of stroke: {probability[1]:.2%}")
        st.write(f"Probability of no stroke: {probability[0]:.2%}")
        
        # Show input data for debugging
        with st.expander("Input Data Used for Prediction"):
            st.write("Feature values sent to model:")
            for i, feat in enumerate(feature_names):
                st.write(f"{feat}: {input_data[0][i]}")
        
except KeyError as e:
    st.error(f"Missing feature in input: {e}")
    st.write("Please check the debug info above to see which features are missing.")
    st.stop()
except Exception as e:
    st.error(f"Error during prediction: {e}")
    st.stop()
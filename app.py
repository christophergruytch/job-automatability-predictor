import streamlit as st
import pandas as pd
import joblib

# loads the trained model
model = joblib.load('automatability_model.joblib')

# loads the dataset so we can get the feature names
df = pd.read_csv('jobs_automatability.csv')
feature_cols = [c for c in df.columns if c not in ['job', 'automatability']]

st.title("Job Automatability Predictor")
st.write("Estimate how automatable a job is (0–100%) based on key skill features.")

st.sidebar.header("Adjust the features")

# creates a slider for each feature
inputs = {}
for col in feature_cols:
    inputs[col] = st.sidebar.slider(
        col.replace('_', ' ').title(),
        min_value=1,
        max_value=10,
        value=5
    )

if st.button("Predict"):
    input_df = pd.DataFrame([inputs])
    prediction = model.predict(input_df)[0]
    prediction = max(0, min(100, round(prediction, 1)))  # keep it between 0 and 100

    st.subheader(f"Predicted Automatability: {prediction}%")

    if prediction >= 70:
        st.success("Highly automatable")
    elif prediction >= 40:
        st.warning("Moderately automatable")
    else:
        st.info("Low automatability")

    # shows the model's feature weights
    st.write("### How the features influence the score")
    weights = pd.DataFrame({
        'Feature': feature_cols,
        'Weight': model.coef_.round(2)
    }).sort_values('Weight', ascending=False)
    st.dataframe(weights, hide_index=True)
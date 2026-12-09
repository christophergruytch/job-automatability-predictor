# Job Automatability Predictor

A machine learning project that predicts how automatable a job is (0–100 scale) based on key skill and task features. The goal is to explore how AI and automation are more likely to transform jobs rather than simply eliminate them—highlighting which characteristics make work more or less susceptible to automation.

## Motivation

Many discussions about AI and jobs focus on binary outcomes (jobs will or won’t disappear). This project takes a more nuanced view by modeling automatability as a continuous score driven by measurable job characteristics such as routine tasks, data processing, physical skill, social skill, creativity, and accountability.

The dataset is synthetic and designed for exploration and learning. It is not trained on real labor-market data.

## Features

- Synthetic dataset of 50 jobs with 6 numerical features (scale 1–10) and an automatability target (0–100).
- Linear Regression model trained to predict automatability.
- Interactive Streamlit app where users can adjust feature sliders and receive:
  - A predicted automatability score (0–100)
  - A simple classification (Low / Moderate / High)
  - The learned feature weights so users can see what drives the prediction

## Dataset

The dataset includes these features:

- physical_skill: Amount of physical/manual work required
- social_skill: Interpersonal and communication demands
- creativity: Need for original thinking or design
- routine_tasks: Degree of repetitive, rule-based work
- data_processing: Volume of structured data handling
- accountability: Level of responsibility, liability, or judgment
- automatability: Target score (higher = more automatable)

Higher data processing and routine tasks tend to increase the predicted score. Higher physical skill and accountability tend to decrease it.

## Model

- Algorithm: Linear Regression (scikit-learn)
- Trained on the full synthetic dataset
- Saved as automatability_model.joblib for use in the app

In exploratory notebook experiments (with a train/test split), Linear Regression outperformed K-Nearest Neighbors, achieving approximately:
- R² ≈ 0.91
- Mean Absolute Error ≈ 5.5 points

## Project Structure

- app.py — Streamlit web app
- train_model.py — Script to (re)create dataset and train model
- jobs_automatability.csv — Synthetic dataset
- automatability_model.joblib — Saved trained model
- requirements.txt
- README.md

## How to Run

1. Clone the repository (or download the files).
2. Create and activate a virtual environment (recommended):
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
3. Install dependencies:
   pip install -r requirements.txt
4. (Optional) Retrain the model:
   python train_model.py
5. Launch the app:
   streamlit run app.py

The app will open in your browser. Use the sidebar sliders to adjust the six features and click Predict.

## Technologies

- Python
- pandas
- scikit-learn
- Streamlit
- joblib

## Notes

- The dataset is fabricated for educational and exploratory purposes.
- Predictions should be interpreted as directional insights rather than precise forecasts of real-world job automation risk.
- Feature weights are visible in the app so the model remains interpretable.

## License

This project is available for educational and portfolio use.
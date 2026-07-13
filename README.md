# Smartphone Price Category Prediction

A machine learning project that predicts a smartphone's price category based on its hardware specifications, with an interactive Streamlit GUI for live predictions.

## Features
- Predicts price category using specs like RAM, storage, camera, and battery
- Two trained classification models: Logistic Regression and Decision Tree
- Interactive Streamlit web app for testing custom specifications

## Tech Stack
- Python
- Scikit-learn (Logistic Regression, Decision Tree)
- Pandas & NumPy
- Streamlit (web app interface)

## Project Structure
- `PhonePricePrediction.ipynb` — Full notebook: data preprocessing, model training, and evaluation
- `app.py` — Streamlit web app for live predictions
- `train.csv` — Training dataset
- `SmartphonePricePrediction_Report.docx` — Full project report

## Features Used for Prediction
- RAM
- Storage
- Camera
- Battery
- (and other smartphone specifications from the dataset)

## How to Run
1. Clone this repository
2. Install dependencies:
3. Run the app:
4. ## How It Works
1. Smartphone specifications are fed into the trained model
2. The model predicts the price category (e.g., Low, Medium, High)
3. Results are displayed instantly through the Streamlit interface

import joblib
import pandas as pd

#helper functions to load the model and make predictions for backend API
MODEL_PATH = 'models/disease_model.joblib'
COLUMNS_PATH = 'models/symptom_columns.joblib'
LABEL_ENCODER_PATH = 'models/label_encoder.joblib'

model = joblib.load(MODEL_PATH)
symptom_columns = joblib.load(COLUMNS_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

def predict_disease(symptoms: list[str], top_k: int = 3) -> list[dict]:
    input_data = pd.DataFrame(columns=symptom_columns)
    input_data.loc[0] = [1 if symptom in symptoms else 0 for symptom in symptom_columns]
    
    probabilities = model.predict_proba(input_data)[0]
    top_k_indices = probabilities.argsort()[-top_k:][::-1]
    
    predictions = []
    for idx in top_k_indices:
        disease = label_encoder.inverse_transform([idx])[0]
        prob = probabilities[idx]
        predictions.append({"disease": disease, "probability": prob})
    
    return predictions
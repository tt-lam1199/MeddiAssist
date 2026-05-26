import pandas as pd
import joblib

DRUG_DATA_PATH = 'data/raw/drugs/drugs_cleaned_dataset.csv'

drug_df = pd.read_csv(DRUG_DATA_PATH)

drug_df.columns = [col.strip().lower().replace(' ', '_') for col in drug_df.columns]
drug_df['medical_condition'] = drug_df['medical_condition'].astype(str).str.strip().str.lower()

#Mapping medical conditions in drug dataset to diseases in disease dataset
condition_mapping = { #Sample
    'diabetes': 'diabetes',
    'hypertension': 'hypertension',
    'asthma': 'asthma',
    'depression': 'depression',
    'arthritis': 'arthritis',
    'heart disease': 'heart_disease',
    'cancer': 'cancer',
}
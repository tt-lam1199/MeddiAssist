import os
import pandas as pd

RAW_PATH = 'data/raw/disease_symptom/Final_Augmented_dataset_Diseases_and_Symptoms.csv'
PROCESSED_PATH = 'data/processed/clean_disease_symptom.csv'

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]
    return df

def preprocess_disease_data() -> None:
    # Implement your data cleaning logic here
    # For example, you might want to drop duplicates, handle missing values, etc.
    df = pd.read_csv(RAW_PATH)
    df = clean_column_names(df)

    # Drop duplicates
    df = df.drop_duplicates()
    # Drop rows with missing values in the 'disease' column
    if 'diseases' in df.columns :
        df = df.dropna(subset=['diseases'])
    #Fill missing values in the 'symptoms' column with 0
    symptoms_cols = [col for col in df.columns if col != 'diseases']
    df[symptoms_cols] = df[symptoms_cols].fillna(0)
    #Normalize labels in the 'disease' column
    df['diseases'] = df['diseases'].str.strip().str.lower()
    #Normalize labels in the symptoms columns between 0 and 1
    for col in symptoms_cols:
        df[col] = df[col].apply(lambda x: 1 if x == 1 else 0)
    
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved cleaned data to {PROCESSED_PATH}")

if __name__ == "__main__":
    preprocess_disease_data()
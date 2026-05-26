import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

DATA_PATH = 'data/processed/clean_disease_symptom.csv'
MODEL_PATH = 'models/disease_model.joblib'
COLUMNS_PATH = 'models/symptom_columns.joblib'
LABEL_ENCODER_PATH = 'models/label_encoder.joblib'

def train_model() -> None:
    df = pd.read_csv(DATA_PATH)
    
    # Separate features and target variable
    X = df.drop('disease', axis=1)
    y = df['disease']
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Train a Random Forest Classifier
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions on the test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Evaluate the model
    top_k_acc = top_k_accuracy_score(y_test, y_prob, k=3)
    print("Accuracy Score:", accuracy_score(y_test, y_pred))
    print("Top-3 Accuracy Score:", top_k_acc)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model and label encoder
    import joblib
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(X.columns.tolist(), COLUMNS_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    print(f"Model and Artifacts saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
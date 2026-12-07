import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import joblib
import warnings

warnings.filterwarnings('ignore')

def load_and_prepare_data():
    print("--- STEP 1: Data Loading & Preprocessing ---")
    clinical_data = load_breast_cancer()
    X = pd.DataFrame(clinical_data.data, columns=clinical_data.feature_names)
    y = clinical_data.target
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Data successfully imputed and scaled.\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, clinical_data.feature_names, scaler

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("--- STEP 2: Predictive Modeling ---")
    
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    return rf_model

def apply_pca(X_train, X_test):
    print("--- STEP 3: Optimization via PCA ---")
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    return X_train_pca, X_test_pca

if __name__ == "__main__":
    print("Starting MediLens AI - Tabular ML Pipeline...\n")
    
    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_prepare_data()
    best_model = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    X_train_pca, X_test_pca = apply_pca(X_train, X_test)
    
    print("Saving model and scaler artifacts...")
    joblib.dump(best_model, 'medilens_rf_model.pkl')
    joblib.dump(scaler, 'medilens_scaler.pkl')
    
    print("Pipeline execution complete! Artifacts saved.")

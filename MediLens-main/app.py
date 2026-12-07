import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
import tensorflow as tf
from PIL import Image
import shap
from transformers import pipeline

st.set_page_config(page_title="MediLens AI", layout="wide", page_icon="🩺")

st.title("🩺 MediLens AI: Clinical Diagnostic Assistant")
st.markdown("Integrated platform with Explainable AI (XAI) and Generative NLP Summaries.")

RF_MODEL_PATH = 'medilens_rf_model.pkl'
SCALER_PATH = 'medilens_scaler.pkl'
CNN_MODEL_PATH = 'medilens_cnn_model.h5'

if not os.path.exists(RF_MODEL_PATH) or not os.path.exists(CNN_MODEL_PATH):
    st.error("⚠️ Model artifacts missing. Run `ml_pipeline.py` and `cnn_pipeline.py` first.")
    st.stop()

@st.cache_resource
def load_ml_artifacts():
    return joblib.load(RF_MODEL_PATH), joblib.load(SCALER_PATH)

@st.cache_resource
def load_dl_model():
    return tf.keras.models.load_model(CNN_MODEL_PATH)

@st.cache_resource
def load_nlp_pipeline():
    return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

rf_model, scaler = load_ml_artifacts()
cnn_model = load_dl_model()
nlp_summarizer = load_nlp_pipeline()

clinical_data = load_breast_cancer()
feature_names = clinical_data.feature_names
default_means = pd.DataFrame(clinical_data.data, columns=feature_names).mean()

tab1, tab2 = st.tabs(["📊 Clinical Metrics (ML & XAI)", "🩻 Radiological Scans (DL)"])

with tab1:
    st.header("Predictive Diagnostics & Explainability")
    col_input, col_results = st.columns([1, 2])
    
    with col_input:
        st.subheader("Patient Inputs")
        mean_radius = st.slider("Mean Radius", 6.0, 30.0, float(default_means['mean radius']))
        mean_texture = st.slider("Mean Texture", 9.0, 40.0, float(default_means['mean texture']))
        mean_perimeter = st.slider("Mean Perimeter", 40.0, 190.0, float(default_means['mean perimeter']))
        mean_area = st.slider("Mean Area", 140.0, 2500.0, float(default_means['mean area']))
        mean_smoothness = st.slider("Mean Smoothness", 0.05, 0.16, float(default_means['mean smoothness']))

    with col_results:
        if st.button("Generate Explainable Diagnosis", type="primary"):
            with st.spinner("Analyzing data and generating insights..."):
                patient_data = default_means.copy()
                patient_data['mean radius'] = mean_radius
                patient_data['mean texture'] = mean_texture
                patient_data['mean perimeter'] = mean_perimeter
                patient_data['mean area'] = mean_area
                patient_data['mean smoothness'] = mean_smoothness
                
                patient_array = patient_data.values.reshape(1, -1)
                patient_scaled = scaler.transform(patient_array)
                
                prediction = rf_model.predict(patient_scaled)[0]
                probability = rf_model.predict_proba(patient_scaled)[0]
                diagnosis = "Benign (Negative)" if prediction == 1 else "Malignant (Positive)"
                confidence = probability[prediction] * 100
                
                st.subheader(f"Diagnosis: {diagnosis}")
                st.progress(float(probability[prediction]))
                st.write(f"**Confidence:** {confidence:.2f}%")
                st.divider()
                
                st.subheader("Model Ethics: Why did the AI decide this?")
                explainer = shap.TreeExplainer(rf_model)
                shap_values = explainer.shap_values(patient_scaled)
                if isinstance(shap_values, list):
                    target_shap = shap_values[1][0]
                elif len(np.array(shap_values).shape) == 3:
                    target_shap = shap_values[0, :, 1]
                else:
                    target_shap = shap_values[0]                
                top_5_idx = np.argsort(np.abs(target_shap))[-5:]
                top_5_features = [feature_names[i] for i in top_5_idx]
                top_5_values = target_shap[top_5_idx]
                
                fig, ax = plt.subplots(figsize=(6, 3))
                colors = ['red' if v > 0 else 'green' for v in top_5_values]
                ax.barh(top_5_features, top_5_values, color=colors)
                ax.set_xlabel("Impact on Risk Score (Red = Increases Risk)")
                ax.set_title("Top 5 Influencing Metrics")
                st.pyplot(fig)
                st.divider()
                
                st.subheader("Patient Summary (Plain English)")
                risk_level = "high" if prediction == 0 else "low"
                technical_prompt = (
                    f"Patient has a {risk_level} diagnostic risk. "
                    f"Key metrics driving this include {top_5_features[-1]} and {top_5_features[-2]}. "
                    f"The AI confidence is {confidence:.1f} percent. Medical consultation is advised."
                )
                summary = nlp_summarizer(technical_prompt, max_length=50, min_length=15, do_sample=False)
                st.info(f"🗣️ **AI Notes:** {summary[0]['summary_text']}")

with tab2:
    st.header("CNN Radiograph Classifier")
    st.markdown("Upload a patient X-Ray to process it through the MobileNetV2 architecture.")
    uploaded_file = st.file_uploader("Upload Medical Scan (JPG/PNG)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Scan", width=400)
        
        if st.button("Process Image via CNN"):
            with st.spinner("Running through deep neural network..."):
                img_resized = image.resize((224, 224))
                img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
                
                prediction = cnn_model.predict(img_array)[0][0]
                st.divider()
                if prediction > 0.5:
                    st.error(f"**Detection:** Anomaly Found (Confidence: {prediction*100:.2f}%)")
                else:
                    st.success(f"**Detection:** Normal Scan (Confidence: {(1-prediction)*100:.2f}%)")
                st.caption("Note: This vision model is an architectural PoC currently using default ImageNet weights.")

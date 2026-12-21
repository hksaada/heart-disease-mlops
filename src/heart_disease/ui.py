"""Interfaz Streamlit para predecir enfermedad cardíaca consumiendo la API."""

import os
import requests
import streamlit as st
from pydantic import ValidationError

from heart_disease.schemas import Prediccion

# Configuración de la API
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = (3, 15)

st.set_page_config(page_title="Predicción de enfermedad cardíaca", page_icon="❤️")
st.title("Predicción de enfermedad cardíaca")
st.caption(f"API: {API_URL}")

# --- Diccionarios de traducción (Texto legible -> Código numérico) ---
MAPEO_SEXO = {"Femenino": 0, "Masculino": 1}
MAPEO_CP = {
    "Angina típica": 1,
    "Angina atípica": 2,
    "Dolor no anginoso": 3,
    "Asintomático": 4,
}
MAPEO_FBS = {"No": 0, "Sí": 1}
MAPEO_RESTECG = {
    "Normal": 0,
    "Anomalía ST-T": 1,
    "Hipertrofia ventricular": 2,
}
MAPEO_EXANG = {"No": 0, "Sí": 1}
MAPEO_SLOPE = {
    "Ascendente": 1,
    "Plana": 2,
    "Descendente": 3,
}
MAPEO_THAL = {
    "Normal": 3,
    "Defecto fijo": 6,
    "Defecto reversible": 7,
}

with st.form("paciente"):
    st.subheader("Datos del paciente")
    
    # Fila 1: Datos numéricos básicos
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Edad (años)", min_value=1, max_value=120, value=50)
    with col2:
        sexo_label = st.selectbox("Sexo", list(MAPEO_SEXO.keys()))
    with col3:
        cp_label = st.selectbox("Tipo de dolor de pecho", list(MAPEO_CP.keys()))

    # Fila 2: Otros numéricos
    col1, col2, col3 = st.columns(3)
    with col1:
        trestbps = st.number_input("Presión arterial en reposo (mmHg)", min_value=50, max_value=250, value=120)
    with col2:
        chol = st.number_input("Colesterol (mg/dl)", min_value=100, max_value=600, value=200)
    with col3:
        fbs_label = st.selectbox("Glucemia en ayunas > 120 mg/dl", list(MAPEO_FBS.keys()))

    # Fila 3: ECG y frecuencia cardíaca
    col1, col2, col3 = st.columns(3)
    with col1:
        restecg_label = st.selectbox("Resultado del ECG en reposo", list(MAPEO_RESTECG.keys()))
    with col2:
        thalach = st.number_input("Frecuencia cardíaca máxima", min_value=60, max_value=220, value=150)
    with col3:
        exang_label = st.selectbox("Angina inducida por ejercicio", list(MAPEO_EXANG.keys()))

    # Fila 4: oldpeak, slope, ca, thal
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        oldpeak = st.number_input("Depresión ST (oldpeak)", min_value=0.0, max_value=10.0, value=1.0)
    with col2:
        slope_label = st.selectbox("Pendiente del segmento ST", list(MAPEO_SLOPE.keys()))
    with col3:
        ca = st.number_input("Número de vasos (0-3)", min_value=0, max_value=3, value=0)
    with col4:
        thal_label = st.selectbox("Talasemia", list(MAPEO_THAL.keys()))

    enviado = st.form_submit_button("Predecir")

if enviado:
    # Traducimos las etiquetas a los códigos numéricos
    payload = {
        "age": int(age),
        "sex": MAPEO_SEXO[sexo_label],
        "cp": MAPEO_CP[cp_label],
        "trestbps": int(trestbps),
        "chol": int(chol),
        "fbs": MAPEO_FBS[fbs_label],
        "restecg": MAPEO_RESTECG[restecg_label],
        "thalach": int(thalach),
        "exang": MAPEO_EXANG[exang_label],
        "oldpeak": float(oldpeak),
        "slope": MAPEO_SLOPE[slope_label],
        "ca": int(ca),
        "thal": MAPEO_THAL[thal_label],
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.Timeout:
        st.error("La API tardó demasiado. No se obtuvo una predicción.")
    except requests.ConnectionError:
        st.error("No se puede conectar con la API. Comprueba API_URL y el servicio.")
    else:
        try:
            resultado = Prediccion.model_validate(response.json())
        except (requests.exceptions.JSONDecodeError, ValidationError):
            st.error("Respuesta incompatible con el contrato. No se muestra predicción.")
        else:
            st.metric("Probabilidad de enfermedad", f"{resultado.probabilidad:.2%}")
            st.progress(resultado.probabilidad)
            
            if resultado.enfermedad == 1:
                st.error("🔴 El modelo predice **presencia de enfermedad cardíaca**.")
            else:
                st.success("🟢 El modelo predice **ausencia de enfermedad cardíaca**.")
                
            st.caption(f"Umbral: {resultado.umbral:g} · Modelo: {resultado.model_version}")
            st.info("Esta es una predicción del modelo, no un diagnóstico médico real.")
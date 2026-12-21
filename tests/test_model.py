"""Pruebas automatizadas del modelo."""
import pandas as pd

from heart_disease.predict import predict_df

import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline

from heart_disease.config import load_config, tracking_uri

from fastapi.testclient import TestClient
from heart_disease.api import app

def test_carga_modelo():
    """Comprueba que el pipeline registrado puede cargarse."""

    # Cargar configuración
    cfg = load_config()

    # Configurar MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # Obtener el modelo registrado
    nombre_modelo = cfg["mlflow"]["modelo_registrado"]

    uri_modelo = f"models:/{nombre_modelo}/1"

    # Cargar el modelo
    modelo = mlflow.sklearn.load_model(uri_modelo)

    # Comprobar que es un pipeline
    assert isinstance(modelo, Pipeline)

    # Comprobar sus componentes
    assert "preprocessor" in modelo.named_steps
    assert "classifier" in modelo.named_steps


def test_prediccion_valida():
    """Comprueba que el modelo realiza una predicción válida."""

    # Cargar configuración
    cfg = load_config()

    # Configurar MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # Cargar el modelo registrado
    nombre_modelo = cfg["mlflow"]["modelo_registrado"]
    uri_modelo = f"models:/{nombre_modelo}/1"

    modelo = mlflow.sklearn.load_model(uri_modelo)

    # Crear un paciente ficticio
    paciente = pd.DataFrame([{
        "age": 55,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 250,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.5,
        "slope": 2,
        "ca": 0,
        "thal": 3
    }])

    # Realizar la predicción
    resultado = predict_df(
        modelo,
        paciente,
        umbral=cfg["modelos"]["umbral"]
    )

    # Comprobar los resultados
    assert len(resultado) == 1

    assert resultado["enfermedad"].iloc[0] in [0, 1]

    assert 0 <= resultado["probabilidad"].iloc[0] <= 1


def test_prediccion_invalida():
    """Comprueba que la API rechaza entradas incompletas."""

    # Crear cliente de pruebas
    with TestClient(app) as client:

        # Paciente con datos incompletos
        paciente_invalido = {
            "age": 55,
            "sex": 1
        }

        # Enviar petición a la API
        respuesta = client.post(
            "/predict",
            json=paciente_invalido
        )

        # Comprobar que FastAPI rechaza la entrada
        assert respuesta.status_code == 422

        # Comprobar que devuelve información del error
        assert "detail" in respuesta.json()
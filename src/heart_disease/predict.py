"""Funciones para cargar el modelo y hacer predicciones."""

import mlflow
import pandas as pd

from .config import load_config, tracking_uri


def load_model(cfg: dict):
    """Carga el modelo registrado en MLflow y sus metadatos.

    Args:
        cfg: Configuración del proyecto.

    Returns:
        tuple: (modelo, metadatos) donde metadatos incluye umbral y versión.
    """
    # Configuramos MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))
    
    nombre_modelo = cfg["mlflow"]["modelo_registrado"]
    
    # Cargamos la versión indicada en dev.yaml
    version_modelo = str(cfg["mlflow"]["version_modelo"])

    uri_modelo = f"models:/{nombre_modelo}/{version_modelo}"
    
    print(f"Cargando modelo desde: {uri_modelo}")
    modelo = mlflow.sklearn.load_model(uri_modelo)
    
    # Obtenemos los metadatos del modelo seleccionado
    metadatos = {
        "umbral": cfg["modelos"]["umbral"],
        "model_version": version_modelo
    }
        
    print(f"Modelo cargado: versión {metadatos['model_version']} con umbral {metadatos['umbral']}")
    
    return modelo, metadatos


def predict_df(modelo, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Hace una predicción sobre un DataFrame.

    Args:
        modelo: Pipeline de scikit-learn entrenado.
        df: DataFrame con las características de entrada (sin la columna target).
        umbral: Umbral para decidir si es clase 1.

    Returns:
        pd.DataFrame: DataFrame con columnas 'enfermedad' (0/1) y 'probabilidad'.
    """
    # Obtenemos las probabilidades de la clase 1
    probabilidades = modelo.predict_proba(df)[:, 1]
    
    # Aplicamos el umbral
    predicciones = (probabilidades >= umbral).astype(int)
    
    # Devolvemos un DataFrame con los resultados
    return pd.DataFrame({
        "enfermedad": predicciones,
        "probabilidad": probabilidades
    })
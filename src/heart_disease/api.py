"""API de predicción de enfermedad cardíaca con FastAPI.

Arranque (desde la raíz del proyecto):

    uv run uvicorn heart_disease.api:app --host 127.0.0.1 --port 8000

Documentación interactiva: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from .config import load_config
from .predict import load_model, predict_df
from .schemas import Paciente, Prediccion

# Estado compartido por los endpoints y rellenado durante el ciclo de vida
# de la aplicación (una vez al arrancar, no por cada petición).
estado: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona los recursos compartidos durante la vida de la API."""
    # Cargamos la configuración y el modelo al arrancar la API
    cfg = load_config()
    modelo, metadatos = load_model(cfg)

    # Guardamos el modelo y sus metadatos en el estado compartido
    estado.update(
        modelo=modelo,
        umbral=metadatos["umbral"],
        model_version=metadatos["model_version"]
    )

    print(f"Cargado modelo: {estado['model_version']} con umbral {estado['umbral']}")

    yield
    
    # Evita conservar referencias al modelo después de cerrar la API.
    estado.clear()


app = FastAPI(
    title="API de predicción de enfermedad cardíaca",
    version="1.0",
    lifespan=lifespan
)


@app.get("/health")
def health() -> dict:
    """Devuelve el estado de salud y la versión del modelo cargado."""
    return {"status": "ok", "model_version": estado.get("model_version")}


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    """Predice la probabilidad de enfermedad cardíaca de un paciente."""
    # Comprobamos si el modelo está cargado en el estado compartido
    if "modelo" not in estado:
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    # Convertimos el objeto Pydantic a un DataFrame de una fila
    df_paciente = pd.DataFrame([paciente.model_dump()])

    # Obtenemos la predicción
    df_prediccion = predict_df(estado["modelo"], df_paciente, estado["umbral"])

    # Extraemos los valores de la predicción
    resultado = Prediccion(
        enfermedad=int(df_prediccion["enfermedad"].iloc[0]),
        probabilidad=float(df_prediccion["probabilidad"].iloc[0]),
        umbral=float(estado["umbral"]),
        model_version=str(estado["model_version"])
    )
    return resultado
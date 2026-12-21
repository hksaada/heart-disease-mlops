"""Esquemas de Pydantic para validar la entrada y salida de la API."""

from pydantic import BaseModel, Field


class Paciente(BaseModel):
    """Esquema con los datos clínicos de un paciente.
    
    Los tipos y rangos se validan automáticamente por Pydantic.
    """
    age: int = Field(..., ge=1, le=120, description="Edad en años")
    sex: int = Field(..., ge=0, le=1, description="Sexo: 0 femenino, 1 masculino")
    cp: int = Field(..., ge=1, le=4, description="Tipo de dolor de pecho (1-4)")
    trestbps: int = Field(..., ge=50, le=250, description="Presión arterial en reposo (mmHg)")
    chol: int = Field(..., ge=100, le=600, description="Colesterol sérico (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Glucemia en ayunas > 120 mg/dl (0/1)")
    restecg: int = Field(..., ge=0, le=2, description="Resultado del ECG en reposo (0-2)")
    thalach: int = Field(..., ge=60, le=220, description="Frecuencia cardíaca máxima alcanzada")
    exang: int = Field(..., ge=0, le=1, description="Angina inducida por ejercicio (0/1)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="Depresión ST inducida por ejercicio")
    slope: int = Field(..., ge=1, le=3, description="Pendiente del segmento ST (1-3)")
    ca: int = Field(..., ge=0, le=3, description="Número de vasos principales coloreados (0-3)")
    thal: int = Field(..., ge=0, le=7, description="Talasemia (3, 6, 7)")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 55,
                "sex": 1,
                "cp": 4,
                "trestbps": 140,
                "chol": 250,
                "fbs": 0,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 1.5,
                "slope": 3,
                "ca": 0,
                "thal": 3
            }
        }


class Prediccion(BaseModel):
    """Esquema con el resultado de la predicción."""
    enfermedad: int = Field(..., description="0 = sano, 1 = enfermedad")
    probabilidad: float = Field(..., ge=0.0, le=1.0, description="Probabilidad de enfermedad")
    umbral: float = Field(..., description="Umbral usado para la decisión")
    model_version: str = Field(..., description="Versión del modelo registrado")
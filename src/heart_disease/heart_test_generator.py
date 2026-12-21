import pandas as pd
import numpy as np
from heart_disease.config import load_config, resolve_path

def generar_dataset_sintetico(n_filas: int = 1000, semilla: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético con datos clínicos aleatorios pero realistas.
    
    Args:
        n_filas: Número de filas a generar.
        semilla: Semilla para reproducibilidad.
        
    Returns:
        pd.DataFrame con las 13 features del dataset Heart Disease.
    """
    rng = np.random.default_rng(semilla)  # Generador moderno de numpy

    datos = {
        # Numéricas continuas: usamos rangos amplios pero realistas
        "age": rng.integers(29, 78, size=n_filas),
        "trestbps": rng.integers(90, 201, size=n_filas),
        "chol": rng.integers(120, 565, size=n_filas),
        "thalach": rng.integers(70, 203, size=n_filas),
        "oldpeak": np.round(rng.uniform(0.0, 6.2, size=n_filas), 1),

        # Categóricas: elegimos de una lista de valores válidos
        "sex": rng.choice([0, 1], size=n_filas),
        "cp": rng.choice([1, 2, 3, 4], size=n_filas),
        "fbs": rng.choice([0, 1], size=n_filas),
        "restecg": rng.choice([0, 1, 2], size=n_filas),
        "exang": rng.choice([0, 1], size=n_filas),
        "slope": rng.choice([1, 2, 3], size=n_filas),
        "ca": rng.choice([0, 1, 2, 3], size=n_filas),
        "thal": rng.choice([3, 6, 7], size=n_filas),
    }

    df = pd.DataFrame(datos)
    
    return df


if __name__ == "__main__":

    # Cargar configuración
    cfg = load_config()

    # Generar dataset sintético
    df_test = generar_dataset_sintetico(
        n_filas=1000,
        semilla=42
    )

    # Obtener la ruta desde dev.yaml
    ruta_salida = resolve_path(
        cfg["batch"]["ruta_entrada"]
    )

    # Crear directorio si no existe
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    # Guardar CSV
    df_test.to_csv(ruta_salida, index=False)

    print(f"Archivo generado: {ruta_salida}")
    print(f"Registros: {len(df_test)}")
    print(df_test.head())

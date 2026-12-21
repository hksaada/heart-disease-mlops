"""Funciones para cargar y validar los datos de Heart Disease."""

from pathlib import Path
from typing import Any

import pandas as pd

from heart_disease.config import load_config, resolve_path


def load_data(cfg: dict[str, Any] | None = None, es_entrenamiento: bool = True) -> pd.DataFrame:
    """Lee el CSV y comprueba que contiene las columnas esperadas.

    Args:
        cfg: Configuración del proyecto. Si es None, se carga automáticamente.
        es_entrenamiento: Si es True, se espera que el CSV contenga la columna objetivo.
                          Si es False (inferencia), no se espera.

    Returns:
        pd.DataFrame: DataFrame con los datos cargados.

    Raises:
        FileNotFoundError: Si el archivo CSV no existe.
        ValueError: Si faltan columnas obligatorias en el CSV.
    """
    if cfg is None:
        cfg = load_config()

    # Obtenemos la ruta del CSV desde la configuración
    ruta_csv = resolve_path(cfg["datos"]["ruta_csv"])

    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encuentra el archivo CSV: {ruta_csv}")

    df = pd.read_csv(ruta_csv)

    # Recuperamos las listas de columnas desde el config
    columnas_numericas = cfg["datos"]["variables_numericas"]
    columnas_categoricas = cfg["datos"]["variables_categoricas"]
    columna_objetivo = cfg["datos"]["columna_objetivo"]

    # Construimos la lista de columnas esperadas
    if es_entrenamiento:
        columnas_esperadas = columnas_numericas + columnas_categoricas + [columna_objetivo]
    else:
        columnas_esperadas = columnas_numericas + columnas_categoricas

    # Validamos que no falte ninguna columna
    columnas_faltantes = [c for c in columnas_esperadas if c not in df.columns]
    if columnas_faltantes:
        raise ValueError(
            f"Faltan columnas en el CSV ({ruta_csv}): {columnas_faltantes}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    return df


def split_features_target(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Separa las características (X) de la variable objetivo (y).

    Args:
        df: DataFrame completo.
        cfg: Configuración que indica el nombre de la columna objetivo.

    Returns:
        tuple: (X, y) donde X es el DataFrame de predictoras y y es la Serie objetivo.
    """
    columna_objetivo = cfg["datos"]["columna_objetivo"]

    # Verificamos que la columna objetivo existe (por si acaso)
    if columna_objetivo not in df.columns:
        raise KeyError(f"La columna objetivo '{columna_objetivo}' no está en el DataFrame.")

    X = df.drop(columns=[columna_objetivo])
    y = df[columna_objetivo]

    return X, y